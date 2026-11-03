import torch
import torch.nn as nn
import torch.nn.functional as F

class LatentDynamicsModel(nn.Module):
    """
    Action-Conditioned Recurrent Latent Transition Model with Grounded Collision Head.
    
    Predicts next latent state \hat{z}_{t+1} and collision risk \hat{c}_{t+1}
    conditioned on current latent state z_t in R^64 and holonomic action a_t in R^3.
    """
    def __init__(self, latent_dim=64, action_dim=3, hidden_dim=256):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        # Input feature fusion: [z_t, a_t] -> feature vector
        self.input_encoder = nn.Sequential(
            nn.Linear(latent_dim + action_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True)
        )

        # Recurrent Transition Core (GRU cell)
        self.gru = nn.GRUCell(input_size=128, hidden_size=hidden_dim)

        # Residual Latent Transition Head: predicts \Delta z_t where \hat{z}_{t+1} = z_t + \Delta z_t
        self.transition_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, latent_dim)
        )

        # Grounded Collision Head: predicts collision logit \hat{c}_{t+1} in [0, 1]
        self.collision_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1)
        )

    def init_hidden(self, batch_size, device):
        return torch.zeros(batch_size, self.hidden_dim, device=device)

    def forward_step(self, z_t, a_t, h_prev):
        """
        Single transition step:
          z_t: (B, latent_dim)
          a_t: (B, action_dim)
          h_prev: (B, hidden_dim)
        Returns:
          next_z: (B, latent_dim)
          collision_logit: (B, 1)
          next_h: (B, hidden_dim)
        """
        inputs = torch.cat([z_t, a_t], dim=-1)
        feat = self.input_encoder(inputs)
        next_h = self.gru(feat, h_prev)
        
        delta_z = self.transition_head(next_h)
        next_z = z_t + delta_z  # Residual transition
        collision_logit = self.collision_head(next_h)

        return next_z, collision_logit, next_h

    def forward_sequence(self, z_seq, a_seq, h_init=None):
        """
        Sequence forward pass for training with Teacher Forcing:
          z_seq: (B, T, latent_dim) - ground truth latents z_0 ... z_{T-1}
          a_seq: (B, T, action_dim) - actions a_0 ... a_{T-1}
        Returns:
          pred_z_seq: (B, T, latent_dim) - predicted next latents \hat{z}_1 ... \hat{z}_T
          pred_col_seq: (B, T, 1) - predicted collision logits
        """
        batch_size, seq_len, _ = z_seq.shape
        device = z_seq.device

        if h_init is None:
            h = self.init_hidden(batch_size, device)
        else:
            h = h_init

        pred_z_list = []
        pred_col_list = []

        for t in range(seq_len):
            z_t = z_seq[:, t]
            a_t = a_seq[:, t]
            next_z, col_logit, h = self.forward_step(z_t, a_t, h)
            pred_z_list.append(next_z.unsqueeze(1))
            pred_col_list.append(col_logit.unsqueeze(1))

        pred_z_seq = torch.cat(pred_z_list, dim=1)
        pred_col_seq = torch.cat(pred_col_list, dim=1)

        return pred_z_seq, pred_col_seq

    @torch.no_grad()
    def rollout_imagination(self, initial_z, action_sequence):
        """
        Autoregressive multi-step open-loop rollout in imagination (no observation feedback):
          initial_z: (B, latent_dim)
          action_sequence: (B, Horizon, action_dim)
        Returns:
          imagined_z_traj: (B, Horizon, latent_dim)
          imagined_collision_probs: (B, Horizon, 1)
        """
        batch_size, horizon, _ = action_sequence.shape
        device = initial_z.device
        h = self.init_hidden(batch_size, device)

        z_current = initial_z
        z_traj = []
        col_probs = []

        for t in range(horizon):
            a_t = action_sequence[:, t]
            z_next, col_logit, h = self.forward_step(z_current, a_t, h)
            prob = torch.sigmoid(col_logit)

            z_traj.append(z_next.unsqueeze(1))
            col_probs.append(prob.unsqueeze(1))
            z_current = z_next  # Autoregressive feedback!

        return torch.cat(z_traj, dim=1), torch.cat(col_probs, dim=1)
