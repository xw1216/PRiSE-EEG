import torch
from torch import Tensor, nn


class RMSELoss(nn.Module):
    def __init__(self, reduction='mean', *args, **kwargs):
        super().__init__( *args, **kwargs)
        self.loss = nn.MSELoss(reduction=reduction)

    def forward(self, y_hat: Tensor, y: Tensor):
        return torch.sqrt(self.loss(y_hat, y))


class InfoNCELoss(nn.Module):
    def __init__(self, temperature: float, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.temperature = temperature

    def forward(self, y_hat: Tensor, y: Tensor):
        y = y.view(-1, 1)
        mask = torch.eq(y, y.T).float()
        self_mask = torch.eye(y.size(0), device=y.device, dtype=torch.bool)
        mask = mask.masked_fill(self_mask, 0)

        # [batch_size * n_tasks, dim]
        y_hat = torch.nn.functional.normalize(y_hat, p=2, dim=1)

        # cosine similarity
        sim_matrix = torch.matmul(y_hat, y_hat.T) / self.temperature

        # keep value stable for exp
        logits = sim_matrix - sim_matrix.max(dim=1, keepdim=True)[0].detach()
        exp_logits = torch.exp(logits)
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)
        mean_log_prob = (mask * log_prob).sum(dim=1) / (mask.sum(dim=1) + 1e-8)
        loss = -mean_log_prob.mean()

        return loss