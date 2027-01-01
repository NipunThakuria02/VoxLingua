import numpy as np
import pytest

from voxlingua.language import apply_trained_head, apply_upload_refinement, upload_candidate


def ranked(first, second, score):
    return [{'label': first, 'score': 0.55}, {'label': second, 'score': score}]


@pytest.mark.parametrize('first, target, score, token', [
    ('Kumaoni', 'Hindi', 0.10, 50276),
    ('Chhattisgarhi', 'Hindi', 0.20, 50276),
    ('Khariboli', 'Hindi', 0.03, 50276),
    ('Malayalam', 'Tamil', 0.045, 50287),
    ('Kannada', 'Tamil', 0.23, 50287),
])
def test_refinement_exposes_original_scores(first, target, score, token):
    top5 = ranked(first, target, score)
    result = {'top_label': first, 'top_score': top5[0]['score'], 'top5': top5}
    apply_upload_refinement(result, upload_candidate(top5), token, 0.8)
    assert result['top_label'] == target
    assert result['top_score'] == score
    assert result['top5'] == ranked(first, target, score)
    assert result['upload_refinement']['vaani_first'] == first


@pytest.mark.parametrize('first, second, score', [
    ('Telugu', 'Tamil', 0.22), ('Bengali', 'Hindi', 0.25), ('Hindi', 'Tamil', 0.28),
    ('Malayalam', 'Tamil', 0.044), ('Chhattisgarhi', 'Bengali', 0.24),
])
def test_candidate_preserves_other_or_weak_predictions(first, second, score):
    assert upload_candidate(ranked(first, second, score)) is None


@pytest.mark.parametrize('token, score', [(50287, 0.699), (50299, 0.96)])
def test_secondary_model_must_pick_the_candidate_above_its_gate(token, score):
    top5 = ranked('Kannada', 'Tamil', 0.2)
    result = {'top_label': 'Kannada', 'top_score': 0.55, 'top5': top5}
    apply_upload_refinement(result, upload_candidate(top5), token, score)
    assert result['top_label'] == 'Kannada'
    assert result['upload_refinement']['applied'] is False


@pytest.mark.parametrize('vaani_score, boost, languages, decided, label', [
    (0.4, 5.0, ['Hindi'], True, 'Hindi'),        # Vaani unsure, layer confident: override
    (0.6, 5.0, ['Hindi'], False, 'Khariboli'),   # Vaani already confident: keep it
    (0.4, 0.0, ['Hindi'], False, 'Khariboli'),   # layer below its gate: keep Vaani
    (0.4, 5.0, ['Tamil'], False, 'Khariboli'),   # never trained on this language: keep Vaani
])
def test_trained_head_only_overrides_when_confident_in_a_trained_language(vaani_score, boost, languages, decided, label):
    labels = {0: 'Khariboli', 1: 'Hindi', 2: 'Tamil'}
    head = {'weight': np.array([[0.], [boost], [0.]]), 'bias': np.zeros(3), 'languages': np.array(languages)}
    result = {'top_label': 'Khariboli', 'top_score': vaani_score, 'top5': []}
    assert apply_trained_head(result, labels, np.array([1., 0., -3.]), np.array([1.]), head) is decided
    assert result['top_label'] == label
    assert ('trained_head' in result) is decided
