import math

import torch

HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def _move(x, y_prev, th, dZ, VF):
    V, S = x[..., 0], x[..., 1]
    mu, kappa, theta, xi, rho = (th[:, i : i + 1] for i in range(5))
    dWs = (y_prev - mu + 0.5 * V) / torch.sqrt(V)
    dWv = rho * dWs + torch.sqrt(1 - rho**2) * dZ
    S = S + S * (mu + torch.sqrt(torch.clamp(V, min=VF)) * dWs)
    V = V + kappa * (theta - V) + xi * torch.sqrt(V) * dWv
    return torch.stack([torch.clamp(V, min=VF), S], dim=-1)


def _dmeasure(V, y, mu):
    d = (y - (mu - 0.5 * V)) / torch.sqrt(V)
    return -0.5 * d * d - 0.5 * torch.log(V) - HALF_LOG_2PI


class Model:
    """x (B, J, 2) = (V, S); one row of th (B, 6) per filter."""

    def __init__(self, data, thetas, units, dev, gen):
        f32 = {"dtype": torch.float32, "device": dev}
        self.gen, self.f32 = gen, f32
        self.th = torch.tensor(thetas, **f32)
        self.ys = torch.tensor(data.ys[units].T, **f32)[
            :, :, None
        ].contiguous()  # (T, B, 1)
        self.y_prev = torch.tensor(data.y_prev, **f32)
        self.S0, self.VF = data.S0, data.V_floor
        self.move = torch.compile(_move)
        self.dens = torch.compile(_dmeasure)

    def rinit(self, J):
        V0 = self.th[:, 5:6].expand(-1, J)
        return torch.stack([V0, torch.full_like(V0, self.S0)], dim=-1)

    def rprocess(self, x, t):
        dZ = torch.randn(x.shape[:-1], generator=self.gen, **self.f32)
        return self.move(x, self.y_prev[t], self.th, dZ, self.VF)

    def dmeasure(self, x, y):
        return self.dens(x[..., 0], y, self.th[:, 0:1])
