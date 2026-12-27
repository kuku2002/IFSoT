"""Per-method train / frozen-eval loops for the data availability experiments."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from .config import BATCH_SIZE, CKPT, DATA_DIR, fold_dir
from baselines.emogi import DROPOUT as EMOGI_DROP
from baselines.emogi import HIDDEN as EMOGI_HIDDEN
from baselines.emogi import EMOGI
from baselines.hgdc import HIDDEN as HGDC_HIDDEN
from baselines.hgdc import HGDC, HGDCGraphs, ppr_auxiliary
from ifsot.model import IFSoT
from baselines.modig import DROPOUT as MODIG_DROP
from baselines.modig import HIDDEN1, HIDDEN2
from baselines.modig import MODIG, MODIGGraphs, load_modig_graphs

from ifsot import training as ifsot_train
from baselines import emogi as emogi_train
from baselines import hgdc as hgdc_train
from baselines import modig as modig_train


def load_ckpt(path: Path) -> dict:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return (
        blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    )


def ckpt_path(method: str, repeat: int, seed: int, fold: int) -> Path:
    return fold_dir(CKPT[method], repeat, seed, fold) / "model.pt"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ifsot_graphs(data, features: np.ndarray, device: torch.device):
    matrix = torch.tensor(features, dtype=torch.float32)
    return replace(data.graphs, multiomics=matrix).to(device)


@torch.no_grad()
def eval_ifsot(model, loader, device, graphs):
    model.eval()
    scores, labels, genes, alphas = [], [], [], []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        out = model(batch, graphs)
        scores.append(torch.sigmoid(out["cancer"].squeeze(-1)).cpu())
        labels.append(batch["labels"].cpu())
        genes.append(batch["gene_indices"].cpu())
        alphas.append(out["alpha"].squeeze(-1).cpu())
    return (
        torch.cat(genes).numpy(),
        torch.cat(labels).numpy(),
        torch.cat(scores).numpy(),
        torch.cat(alphas).numpy(),
    )


def make_ifsot(data, device: torch.device) -> IFSoT:
    return IFSoT(
        data.embeddings,
        data.sequences.size(1),
        n_omics=data.graphs.multiomics.size(1),
        n_terms=data.graphs.n_terms,
    ).to(device)


def run_ifsot(
    *,
    data,
    features: np.ndarray,
    train_ids: list[int],
    val_ids: list[int],
    device: torch.device,
    train: bool,
    repeat: int,
    seed: int,
    fold: int,
    out_dir: Path,
) -> dict:
    graphs = ifsot_graphs(data, features, device)
    val_loader = data.loader(val_ids, batch_size=BATCH_SIZE, shuffle=False)
    model = make_ifsot(data, device)
    best_epoch = 0
    if train:
        train_seed = seed + fold
        set_seed(train_seed)
        model = make_ifsot(data, device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=ifsot_train.LR,
            weight_decay=ifsot_train.WEIGHT_DECAY,
        )
        y_train = data.labels[train_ids].numpy()
        criterion = ifsot_train.bce_loss(y_train, device)
        train_loader = data.loader(train_ids, batch_size=BATCH_SIZE, shuffle=True)
        best = {"epoch": 0, "auroc": -1.0, "auprc": -1.0, "state": None}
        for epoch in range(1, ifsot_train.EPOCHS + 1):
            loss = ifsot_train.train_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                graphs,
            )
            gene_idx, y_val, scores, alpha = eval_ifsot(
                model, val_loader, device, graphs
            )
            auroc, auprc = _pack_metrics(y_val, scores)
            improved = auprc > best["auprc"] or (
                auprc == best["auprc"] and auroc > best["auroc"]
            )
            if improved:
                best = {
                    "epoch": epoch,
                    "auroc": auroc,
                    "auprc": auprc,
                    "state": {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    },
                    "gene_idx": gene_idx,
                    "y_val": y_val,
                    "scores": scores,
                    "alpha": alpha,
                }
            print(
                f"  epoch {epoch:02d} loss={loss:.4f} AUROC={auroc:.4f} "
                f"AUPRC={auprc:.4f} best@{best['epoch']:02d} "
                f"AUROC={best['auroc']:.4f} AUPRC={best['auprc']:.4f}",
                flush=True,
            )
            if epoch - best["epoch"] >= ifsot_train.PATIENCE:
                print(f"  early stop at epoch {epoch:02d}", flush=True)
                break
        if best["state"] is None:
            raise RuntimeError("no validation checkpoint was stored")
        torch.save(
            {"state_dict": best["state"], "epoch": best["epoch"]}, out_dir / "model.pt"
        )
        best_epoch = best["epoch"]
        return {
            "gene_idx": best["gene_idx"],
            "y": best["y_val"],
            "score": best["scores"],
            "alpha": best["alpha"],
            "best_epoch": best_epoch,
            "auroc": best["auroc"],
            "auprc": best["auprc"],
        }
    state = load_ckpt(ckpt_path("ifsot", repeat, seed, fold))
    model.load_state_dict(state)
    gene_idx, y_val, scores, alpha = eval_ifsot(model, val_loader, device, graphs)
    auroc, auprc = _pack_metrics(y_val, scores)
    return {
        "gene_idx": gene_idx,
        "y": y_val,
        "score": scores,
        "alpha": alpha,
        "best_epoch": 0,
        "auroc": auroc,
        "auprc": auprc,
    }


def _pack_metrics(y, score):
    from ifsot.metrics import auroc_auprc

    return auroc_auprc(y, score)


def emogi_tensors(features: np.ndarray, data, device: torch.device):
    x = torch.tensor(features, dtype=torch.float32, device=device)
    edge_index = data.graphs.ppi_edge_index.to(device)
    labels = data.labels.to(device)
    return x, edge_index, labels


@torch.no_grad()
def eval_emogi(model, x, edge_index, indices, labels):
    model.eval()
    logits = model(x, edge_index).squeeze(-1)[indices]
    return (
        indices.detach().cpu().numpy(),
        labels[indices].cpu().numpy(),
        torch.sigmoid(logits).cpu().numpy(),
    )


def run_emogi(
    *,
    data,
    features: np.ndarray,
    train_ids: list[int],
    val_ids: list[int],
    device: torch.device,
    train: bool,
    repeat: int,
    seed: int,
    fold: int,
    out_dir: Path,
) -> dict:
    x, edge_index, labels = emogi_tensors(features, data, device)
    train_idx = torch.tensor(train_ids, dtype=torch.long, device=device)
    val_idx = torch.tensor(val_ids, dtype=torch.long, device=device)
    model = EMOGI(x.size(1), hidden=EMOGI_HIDDEN, dropout=EMOGI_DROP).to(device)
    if train:
        set_seed(seed + fold)
        optimizer = emogi_train.make_optimizer(model)
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(
                emogi_train.POS_WEIGHT, dtype=torch.float32, device=device
            ),
        )
        best = {"epoch": 0, "auroc": -1.0, "auprc": -1.0, "state": None}
        for epoch in range(1, emogi_train.EPOCHS + 1):
            loss = emogi_train.train_epoch(
                model,
                x,
                edge_index,
                train_idx,
                labels,
                criterion,
                optimizer,
            )
            gene_idx, y_val, scores = eval_emogi(model, x, edge_index, val_idx, labels)
            auroc, auprc = _pack_metrics(y_val, scores)
            improved = auprc > best["auprc"] or (
                auprc == best["auprc"] and auroc > best["auroc"]
            )
            if improved:
                best = {
                    "epoch": epoch,
                    "auroc": auroc,
                    "auprc": auprc,
                    "state": {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    },
                    "gene_idx": gene_idx,
                    "y_val": y_val,
                    "scores": scores,
                }
            if epoch == 1 or epoch % 50 == 0 or improved:
                print(
                    f"  epoch {epoch:04d} loss={loss:.4f} AUROC={auroc:.4f} "
                    f"AUPRC={auprc:.4f} best@{best['epoch']:04d} "
                    f"AUROC={best['auroc']:.4f} AUPRC={best['auprc']:.4f}",
                    flush=True,
                )
            if epoch - best["epoch"] >= emogi_train.PATIENCE:
                print(f"  early stop at epoch {epoch:04d}", flush=True)
                break
        torch.save(
            {"state_dict": best["state"], "epoch": best["epoch"]}, out_dir / "model.pt"
        )
        return {
            "gene_idx": best["gene_idx"],
            "y": best["y_val"],
            "score": best["scores"],
            "alpha": None,
            "best_epoch": best["epoch"],
            "auroc": best["auroc"],
            "auprc": best["auprc"],
        }
    model.load_state_dict(load_ckpt(ckpt_path("emogi", repeat, seed, fold)))
    gene_idx, y_val, scores = eval_emogi(model, x, edge_index, val_idx, labels)
    auroc, auprc = _pack_metrics(y_val, scores)
    return {
        "gene_idx": gene_idx,
        "y": y_val,
        "score": scores,
        "alpha": None,
        "best_epoch": 0,
        "auroc": auroc,
        "auprc": auprc,
    }


def load_ppr(n_nodes: int, edge_index: torch.Tensor) -> torch.Tensor:
    path = DATA_DIR / "ppr_aux.pt"
    if path.is_file():
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if int(blob["n_nodes"]) == n_nodes:
            return blob["edge_index"]
    print("building PPR auxiliary graph...", flush=True)
    edge_aux = ppr_auxiliary(edge_index, n_nodes)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"n_nodes": n_nodes, "edge_index": edge_aux.cpu()}, path)
    return edge_aux


class HGDCCache:
    def __init__(self, orig: np.ndarray, edge_index: torch.Tensor):
        self.orig = orig
        self.edge_index = edge_index
        self.scaler = StandardScaler().fit(orig)
        self.ppr = load_ppr(orig.shape[0], edge_index)

    def graphs(
        self, features: np.ndarray, device: torch.device, *, refit: bool
    ) -> HGDCGraphs:
        if refit:
            scaled = StandardScaler().fit_transform(features)
        else:
            scaled = self.scaler.transform(features)
        return HGDCGraphs(
            x=torch.tensor(scaled, dtype=torch.float32),
            edge_index=self.edge_index,
            edge_index_aux=self.ppr,
        ).to(device)


@torch.no_grad()
def eval_graph(model, graphs, indices, labels):
    model.eval()
    logits = model(graphs).squeeze(-1)[indices]
    return (
        indices.detach().cpu().numpy(),
        labels[indices].cpu().numpy(),
        torch.sigmoid(logits).cpu().numpy(),
    )


def run_hgdc(
    *,
    data,
    cache: HGDCCache,
    features: np.ndarray,
    train_ids: list[int],
    val_ids: list[int],
    device: torch.device,
    train: bool,
    repeat: int,
    seed: int,
    fold: int,
    out_dir: Path,
) -> dict:
    graphs = cache.graphs(features, device, refit=train)
    labels = data.labels.to(device)
    train_idx = torch.tensor(train_ids, dtype=torch.long, device=device)
    val_idx = torch.tensor(val_ids, dtype=torch.long, device=device)
    model = HGDC(graphs.x.size(1), hidden=HGDC_HIDDEN).to(device)
    if train:
        set_seed(seed + fold)
        optimizer = hgdc_train.make_optimizer(model)
        criterion = nn.BCEWithLogitsLoss()
        best = {"epoch": 0, "auroc": -1.0, "auprc": -1.0, "state": None}
        for epoch in range(1, hgdc_train.EPOCHS + 1):
            loss = hgdc_train.train_epoch(
                model, graphs, train_idx, labels, criterion, optimizer
            )
            gene_idx, y_val, scores = eval_graph(model, graphs, val_idx, labels)
            auroc, auprc = _pack_metrics(y_val, scores)
            improved = auprc > best["auprc"] or (
                auprc == best["auprc"] and auroc > best["auroc"]
            )
            if improved:
                best = {
                    "epoch": epoch,
                    "auroc": auroc,
                    "auprc": auprc,
                    "state": {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    },
                    "gene_idx": gene_idx,
                    "y_val": y_val,
                    "scores": scores,
                }
            print(
                f"  epoch {epoch:03d} loss={loss:.4f} AUROC={auroc:.4f} "
                f"AUPRC={auprc:.4f} best@{best['epoch']:03d} "
                f"AUROC={best['auroc']:.4f} AUPRC={best['auprc']:.4f}",
                flush=True,
            )
            if epoch - best["epoch"] >= hgdc_train.PATIENCE:
                print(f"  early stop at epoch {epoch:03d}", flush=True)
                break
        torch.save(
            {"state_dict": best["state"], "epoch": best["epoch"]}, out_dir / "model.pt"
        )
        return {
            "gene_idx": best["gene_idx"],
            "y": best["y_val"],
            "score": best["scores"],
            "alpha": None,
            "best_epoch": best["epoch"],
            "auroc": best["auroc"],
            "auprc": best["auprc"],
        }
    model.load_state_dict(load_ckpt(ckpt_path("hgdc", repeat, seed, fold)))
    gene_idx, y_val, scores = eval_graph(model, graphs, val_idx, labels)
    auroc, auprc = _pack_metrics(y_val, scores)
    return {
        "gene_idx": gene_idx,
        "y": y_val,
        "score": scores,
        "alpha": None,
        "best_epoch": 0,
        "auroc": auroc,
        "auprc": auprc,
    }


class MODIGCache:
    def __init__(self, data, device: torch.device):
        graphs = load_modig_graphs(
            data.genes,
            data.graphs.ppi_edge_index,
            data.graphs.multiomics,
            viewset="full",
        )
        self.views = tuple(edge.to(device) for edge in graphs.views)

    def graphs(self, features: np.ndarray, device: torch.device) -> MODIGGraphs:
        return MODIGGraphs(
            x=torch.tensor(features, dtype=torch.float32, device=device),
            views=self.views,
        )


def run_modig(
    *,
    data,
    cache: MODIGCache,
    features: np.ndarray,
    train_ids: list[int],
    val_ids: list[int],
    device: torch.device,
    train: bool,
    repeat: int,
    seed: int,
    fold: int,
    out_dir: Path,
) -> dict:
    graphs = cache.graphs(features, device)
    labels = data.labels.to(device)
    train_idx = torch.tensor(train_ids, dtype=torch.long, device=device)
    val_idx = torch.tensor(val_ids, dtype=torch.long, device=device)
    model = MODIG(
        graphs.x.size(1),
        hidden_size1=HIDDEN1,
        hidden_size2=HIDDEN2,
        dropout=MODIG_DROP,
    ).to(device)
    if train:
        set_seed(seed + fold)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=modig_train.LR,
            weight_decay=modig_train.WEIGHT_DECAY,
        )
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(
                modig_train.POS_WEIGHT, dtype=torch.float32, device=device
            ),
        )
        best = {"epoch": 0, "auroc": -1.0, "auprc": -1.0, "state": None}
        for epoch in range(1, modig_train.EPOCHS + 1):
            loss = modig_train.train_epoch(
                model, graphs, train_idx, labels, criterion, optimizer
            )
            gene_idx, y_val, scores = eval_graph(model, graphs, val_idx, labels)
            auroc, auprc = _pack_metrics(y_val, scores)
            improved = auprc > best["auprc"] or (
                auprc == best["auprc"] and auroc > best["auroc"]
            )
            if improved:
                best = {
                    "epoch": epoch,
                    "auroc": auroc,
                    "auprc": auprc,
                    "state": {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    },
                    "gene_idx": gene_idx,
                    "y_val": y_val,
                    "scores": scores,
                }
            print(
                f"  epoch {epoch:04d} loss={loss:.4f} AUROC={auroc:.4f} "
                f"AUPRC={auprc:.4f} best@{best['epoch']:04d} "
                f"AUROC={best['auroc']:.4f} AUPRC={best['auprc']:.4f}",
                flush=True,
            )
            if epoch - best["epoch"] >= modig_train.PATIENCE:
                print(f"  early stop at epoch {epoch:04d}", flush=True)
                break
        torch.save(
            {"state_dict": best["state"], "epoch": best["epoch"]}, out_dir / "model.pt"
        )
        return {
            "gene_idx": best["gene_idx"],
            "y": best["y_val"],
            "score": best["scores"],
            "alpha": None,
            "best_epoch": best["epoch"],
            "auroc": best["auroc"],
            "auprc": best["auprc"],
        }
    model.load_state_dict(load_ckpt(ckpt_path("modig", repeat, seed, fold)))
    gene_idx, y_val, scores = eval_graph(model, graphs, val_idx, labels)
    auroc, auprc = _pack_metrics(y_val, scores)
    return {
        "gene_idx": gene_idx,
        "y": y_val,
        "score": scores,
        "alpha": None,
        "best_epoch": 0,
        "auroc": auroc,
        "auprc": auprc,
    }
