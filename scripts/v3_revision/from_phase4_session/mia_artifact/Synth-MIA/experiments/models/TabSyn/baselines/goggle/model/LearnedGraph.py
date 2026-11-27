# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/mia_artifact/Synth-MIA/experiments/models/TabSyn/baselines/goggle/model/LearnedGraph.py --project-root D:\myproject
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import torch
from torch import nn


class LearnedGraph(nn.Module):
    def __init__(self, input_dim, graph_prior, prior_mask, threshold, device):
        super(LearnedGraph, self).__init__()

        self.graph = nn.Parameter(
            torch.zeros(input_dim, input_dim, requires_grad=True, device=device)
        )

        if all(i is not None for i in [graph_prior, prior_mask]):
            self.graph_prior = (
                graph_prior.detach().clone().requires_grad_(False).to(device)
            )
            self.prior_mask = (
                prior_mask.detach().clone().requires_grad_(False).to(device)
            )
            self.use_prior = True
        else:
            self.use_prior = False

        self.act = nn.Sigmoid()
        self.threshold = nn.Threshold(threshold, 0)
        self.device = device

    def forward(self, iter):
        if self.use_prior:
            graph = (
                self.prior_mask * self.graph_prior + (1 - self.prior_mask) * self.graph
            )
        else:
            graph = self.graph

        graph = self.act(graph)
        graph = graph.clone()
        graph = graph * (
            torch.ones(graph.shape[0]).to(self.device)
            - torch.eye(graph.shape[0]).to(self.device)
        ) + torch.eye(graph.shape[0]).to(self.device)

        if iter > 50:
            graph = self.threshold(graph)
        else:
            graph = graph

        return graph