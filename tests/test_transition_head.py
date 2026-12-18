import torch

from wm_candidate_selection.world_model.vjepa2_ac.ac_model import (
    ActionConditionedTransition,
    transition_loss,
)


def test_transition_loss_and_gradient():
    model = ActionConditionedTransition(
        latent_dim=4, action_dim=2, mask_dim=3, hidden_dim=8, dropout=0.0
    )
    output = model(torch.zeros(2, 4), torch.ones(2, 2), torch.zeros(2, 3))
    loss, mse, cos = transition_loss(output, torch.ones_like(output), cosine_weight=0.2)
    torch.testing.assert_close(loss.detach(), mse + 0.2 * cos)
    loss.backward()
    assert model.net[0].weight.grad is not None
