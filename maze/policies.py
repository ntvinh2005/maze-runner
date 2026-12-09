"""Decentralized recurrent Runner and masked, candidate-scoring Administrator."""
import torch
from torch import nn
from torch.distributions import Categorical

from .world import ADMIN_FEATURES, CHANNELS, SCALARS


class Runner(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.width = width
        self.spatial = nn.Sequential(nn.Conv2d(CHANNELS,16,3), nn.Tanh(),
                                     nn.Conv2d(16,16,3), nn.Tanh(), nn.Flatten())
        self.encoder = nn.Sequential(nn.Linear(16*9+SCALARS,width), nn.Tanh())
        self.gru = nn.GRU(width,width,batch_first=True)
        self.move = nn.Linear(width,5)
        self.signal = nn.Linear(width,4)
        self.value = nn.Linear(width,1)

    def forward(self, board, scalar, hidden):
        batch, steps = board.shape[:2]
        encoded = self.spatial(board.flatten(0,1))
        encoded = self.encoder(torch.cat([encoded, scalar.flatten(0,1)],-1))
        state, hidden = self.gru(encoded.reshape(batch,steps,-1),hidden)
        return self.move(state), self.signal(state), self.value(state).squeeze(-1), hidden


class Administrator(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.spatial = nn.Sequential(nn.Conv2d(9,16,3,padding=1),nn.Tanh(),
                                     nn.Conv2d(16,16,3,padding=1),nn.Tanh(),
                                     nn.AdaptiveAvgPool2d(4),nn.Flatten(),nn.Linear(256,width),nn.Tanh())
        self.score = nn.Sequential(nn.Linear(width+ADMIN_FEATURES,width),nn.Tanh(),nn.Linear(width,1))
        self.value = nn.Sequential(nn.Linear(width+ADMIN_FEATURES-5,width),nn.Tanh(),nn.Linear(width,1))

    def forward(self, board, features, mask):
        latent = self.spatial(board)
        expanded = latent[:,None].expand(-1,features.shape[1],-1)
        logits = self.score(torch.cat([expanded,features],-1)).squeeze(-1)
        value = self.value(torch.cat([latent,features[:,0,4:9]],-1)).squeeze(-1)
        return logits.masked_fill(~mask, -torch.inf),value


def tensors(values, device):
    return tuple(torch.as_tensor(value,device=device) for value in values)


def sample(logits, greedy=False):
    policy = Categorical(logits=logits)
    return policy, logits.argmax(-1) if greedy else policy.sample()

