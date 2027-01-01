"""Retrain Vaani's output layer on simulated microphone speech, then compare it on held-out test clips.

Expects labelled WAVs at each SPEECH/<fleurs code>/<train|validation|test>/*.wav and noise WAVs in NOISE.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from voxlingua.audio import decode_audio, make_language_copy, quantize_int16
from voxlingua.language import HEAD_PATH, LanguageService, apply_trained_head

LANGUAGES = {'en_us': 'English', 'hi_in': 'Hindi', 'ta_in': 'Tamil', 'bn_in': 'Bengali', 'te_in': 'Telugu',
             'mr_in': 'Marathi', 'gu_in': 'Gujarati', 'pa_in': 'Punjabi', 'kn_in': 'Kannada', 'ml_in': 'Malayalam',
             'or_in': 'Odia', 'as_in': 'Assamese', 'ur_pk': 'Urdu', 'ne_np': 'Nepali'}
COPIES = 3
# Both chosen on the validation split. Spoken Hindi and Urdu overlap, so the far more common Hindi gets extra weight.
PENALTY = 3e-5
HINDI_WEIGHT = 4


def load(path):
    return make_language_copy(decode_audio(path.read_bytes()))


def simulate(x, noises, rng, seconds, snr_db, reverb_s):
    """Crop, add synthetic room echo and background noise, then drop to a quiet microphone level."""
    length = int(seconds * 16000)
    start = rng.integers(0, max(1, len(x) - length))
    x = x[start:start + length]
    t = np.arange(4800) / 16000
    room = rng.normal(size=4800) * np.exp(-6.9 * t / reverb_s) * 0.06
    room[0] = 1
    y = fftconvolve(x, room)[:len(x)]
    noise = np.resize(noises[rng.integers(len(noises))], len(y))
    noise = noise / (noise.std() + 1e-9) + rng.normal(size=len(y))
    y += noise / noise.std() * y.std() * 10 ** (-snr_db / 20)
    return quantize_int16(y / (y.std() + 1e-9) * 10 ** (-35 / 20))


def fit(logits, embeddings, targets, hindi):
    """Learn a penalised correction to the original layer, so it moves only where the data asks."""
    import torch
    logits, embeddings = torch.tensor(logits), torch.tensor(embeddings)
    targets = torch.tensor(targets)
    balance = 1 / torch.bincount(targets, minlength=logits.shape[1]).clamp(min=1)
    balance[hindi] *= HINDI_WEIGHT
    weight = torch.zeros(logits.shape[1], embeddings.shape[1], requires_grad=True)
    bias = torch.zeros(logits.shape[1], requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=120, line_search_fn='strong_wolfe')

    def loss():
        optimizer.zero_grad()
        value = torch.nn.functional.cross_entropy(logits + embeddings @ weight.T / 10 + bias, targets, weight=balance)
        value = value + PENALTY * (weight ** 2).sum() + 0.01 * (bias ** 2).sum()
        value.backward()
        return value
    optimizer.step(loss)
    return {'weight': (weight / 10).detach().numpy(), 'bias': bias.detach().numpy()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--speech', type=Path, nargs='+', required=True)
    parser.add_argument('--noise', type=Path, required=True)
    parser.add_argument('--upstream', type=Path, default=Path('models/upstream'))
    args = parser.parse_args(argv)
    clips = {split: [(label, load(path)) for code, label in LANGUAGES.items()
                     for root in args.speech for path in sorted((root / code / split).glob('*.wav'))] for split in ('train', 'test')}
    noises = [load(path) for path in sorted(args.noise.glob('*.wav')) if path.stat().st_size < 400_000]
    train_noise, test_noise = noises[::2], noises[1::2]
    service = LanguageService(args.upstream)
    service._load()
    ids = {label: index for index, label in service.labels.items()}
    rng = np.random.default_rng(20261115)

    logits, embeddings, names = [], [], []
    for label, x in clips['train']:
        copies = [simulate(x, train_noise, rng, rng.uniform(3, 12), rng.uniform(10, 35), rng.uniform(.05, .45))
                  for _ in range(COPIES)]
        for clip in [x, *copies]:
            _, score, embedding = service.score(clip)
            logits.append(score)
            embeddings.append(embedding)
            names.append(label)
    logits, embeddings, names = np.array(logits), np.array(embeddings), np.array(names)
    targets = np.array([ids[name] for name in names])
    print(f'Trained on {len(names)} clips from {len(clips["train"])} recordings', flush=True)

    # Leave one language out: how often does the gated layer steal a language it never saw?
    kept = {False: 0, True: 0}
    for label in LANGUAGES.values():
        seen = names != label
        head = {**fit(logits[seen], embeddings[seen], targets[seen], ids['Hindi']),
                'languages': [other for other in LANGUAGES.values() if other != label]}
        for score, embedding in zip(logits[~seen], embeddings[~seen]):
            result = {'top_label': service.labels[int(score.argmax())],
                      'top_score': float(1 / np.exp(score - score.max()).sum())}
            kept[False] += result['top_label'] == label
            apply_trained_head(result, service.labels, score, embedding, head)
            kept[True] += result['top_label'] == label
    print(f'Untrained-language recall: {kept[False]/len(names):.1%} before, {kept[True]/len(names):.1%} after', flush=True)

    head = {**fit(logits, embeddings, targets, ids['Hindi']), 'languages': np.array(list(LANGUAGES.values()))}
    conditions = {'original WAV': lambda x: x, 'microphone 10 s': lambda x: simulate(x, test_noise, rng, 10, 20, .3),
                  'microphone 5 s': lambda x: simulate(x, test_noise, rng, 5, 20, .3)}
    for name, transform in conditions.items():
        correct = {False: Counter(), True: Counter()}
        for label, x in clips['test']:
            clip = transform(x)
            scored = LanguageService.score(service, clip)
            service.score = lambda _: scored  # Both variants share one Vaani pass.
            for trained in correct:
                service._head = head if trained else None
                correct[trained][label] += service.identify(clip)['top_label'] == label
        total = Counter(label for label, _ in clips['test'])
        print(f'Test, {name}: {correct[False].total()}/{total.total()} before, {correct[True].total()}/{total.total()} after',
              *(f'  {label}: {correct[False][label]} -> {correct[True][label]} of {total[label]}' for label in total),
              sep='\n', flush=True)
    np.savez_compressed(HEAD_PATH, weight=head['weight'].astype(np.float32), bias=head['bias'].astype(np.float32),
                        languages=head['languages'])
    print(f'Saved {HEAD_PATH}')


if __name__ == '__main__':
    main()
