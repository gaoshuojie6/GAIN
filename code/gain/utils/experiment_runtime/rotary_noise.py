from contextlib import contextmanager
from hashlib import sha256
import math
from unittest.mock import patch

from .guidance_policy import PAPER_GROUP_NOISE, PAPER_POLICY_ID

PAPER_CENTERED_NOISE = PAPER_GROUP_NOISE["mode"]
CENTERED_GROUP_SIZES = {PAPER_CENTERED_NOISE: PAPER_GROUP_NOISE['member_count']}
GROUP_SIZES = CENTERED_GROUP_SIZES

def centered_member_noise(group, index):
    """Center pointwise across members and keep each marginal variance at one."""
    count=group.shape[0]
    if count<2 or type(index) is not int or not 0<=index<count:
        raise ValueError("invalid centered Gaussian noise member")
    return (group[index]-group.mean(dim=0))*math.sqrt(count/(count-1))


def rotary_basis_seed(valid_time):
    """Deterministic valid-time stream shared across the paired methods."""
    payload = f"ddsa/rotary10/v1/{valid_time:%Y%m%d%H}".encode()
    return int.from_bytes(sha256(payload).digest()[:8], "big")


@contextmanager
def posterior_group_noise(model, member_index, basis_seed, mode):
    """Bind the initial and all Euler draws to one valid-time Gaussian group."""
    import torch
    member_count=GROUP_SIZES[mode]
    if type(member_index) is not int or not 0<=member_index<member_count:
        raise ValueError("group noise member index differs from its mode")
    generator = None
    calls = {"initial": 0, "euler": 0}
    hybrid = model.SDE_Euler_ODE_DPM2M_multi
    euler = model.single_SDE_Euler_DPS_multi

    def draw(x):
        nonlocal generator
        if generator is None:
            generator = torch.Generator(device=x.device).manual_seed(basis_seed)
        if mode in CENTERED_GROUP_SIZES:
            group=torch.empty((member_count,*x.shape), device=x.device, dtype=x.dtype)
            return centered_member_noise(group.normal_(generator=generator),member_index)
        raise ValueError("Only variance-corrected centered noise is supported")

    def run_hybrid(net, inputs, t, dt, conditions, *args, **kwargs):
        calls["initial"] += 1
        return hybrid(net, dict(inputs, x=draw(model.tots(inputs["x"]))), t, dt,
                      conditions, *args, **kwargs)

    def run_euler(net, inputs, t, dt, conditions, noise=None, tots_opt=True, e=None):
        if noise is not None:
            raise ValueError("group noise cannot be combined with prescribed Euler noise")
        calls["euler"] += 1
        return euler(net, inputs, t, dt, conditions, draw(inputs["x"]), tots_opt=tots_opt, e=e)

    with patch.object(model, "SDE_Euler_ODE_DPM2M_multi", run_hybrid), patch.object(
        model, "single_SDE_Euler_DPS_multi", run_euler
    ):
        yield calls
