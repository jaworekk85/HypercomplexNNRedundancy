import math

import pytest
import torch

from scripts.analyze_severity_logits import per_image, metrics, fit_temperature, pair_parts, tail


def test_ce_decomposition_matches_torch_and_is_shift_invariant():
    z = torch.tensor([[3., 1.], [-4., 4.], [0., 0.]], dtype=torch.float64)
    y = torch.tensor([0, 0, 1])
    values = per_image(z, y)
    m = metrics(values)
    assert m['ce'] == pytest.approx(float(torch.nn.functional.cross_entropy(z, y)), abs=1e-14)
    assert m['ce'] == pytest.approx(m['ce_from_correct']+m['ce_from_wrong'], abs=1e-14)
    other = per_image(z+torch.tensor([[100.], [-70.], [20.]]), y)
    torch.testing.assert_close(values['nll'], other['nll'], rtol=0, atol=1e-14)
    assert 0 <= m['brier'] <= 2 and 0 <= m['ece_15'] <= 1


def test_temperature_recovers_known_scale_and_preserves_class_decisions():
    z = torch.tensor([[3*math.log(3), 0.]], dtype=torch.float64).repeat(400, 1)
    y = torch.tensor([0, 0, 0, 1]*100)
    result = fit_temperature(z, y)
    assert result['temperature'] == pytest.approx(3., abs=1e-9)
    assert result['fit_ce_after'] < result['fit_ce_before']
    assert torch.equal(per_image(z, y)['prediction'], per_image(z, y, result['temperature'])['prediction'])


def test_paired_strata_account_for_full_ce_gap_and_direction():
    y = torch.tensor([0, 0, 0, 0])
    a = per_image(torch.tensor([[3., 0.], [0., 3.], [3., 0.], [0., 3.]]), y)
    b = per_image(torch.tensor([[2., 0.], [0., 2.], [0., 2.], [2., 0.]]), y)
    parts = pair_parts(a, b)
    assert all(r['n'] == 1 for r in parts.values())
    assert sum(r['ce_contribution'] for r in parts.values()) == pytest.approx(float((b['nll']-a['nll']).mean()), abs=1e-14)
    assert parts['lost']['ce_contribution'] > 0 and parts['gained']['ce_contribution'] < 0


def test_empty_correctness_group_and_signed_tail_cancellation():
    v = per_image(torch.tensor([[3., 0.], [2., 0.]]), torch.tensor([0, 0]))
    assert metrics(v)['mean_nll_wrong'] is None
    t = tail(torch.tensor([5., -4., 0.], dtype=torch.float64))
    assert t['net_ce'] == pytest.approx(1/3)
    assert t['gross_positive_ce']+t['gross_negative_ce'] == pytest.approx(t['net_ce'])
    assert t['top_positive_contributions']['1'] > t['net_ce']


@pytest.mark.parametrize('temperature', [0, -1, float('nan'), float('inf')])
def test_invalid_temperature_rejected(temperature):
    with pytest.raises(ValueError):
        per_image(torch.ones(2, 2), torch.tensor([0, 1]), temperature)
