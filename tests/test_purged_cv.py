"""B-050 : purged K-fold + embargo (López de Prado 2018, AFML ch. 7)."""

from __future__ import annotations

import numpy as np
import pytest

from portfolio_lab.estimation.ml.cv import purged_kfold_splits


def _folds(**kw):
    return list(purged_kfold_splits(20, 4, label_horizon=2, **kw))


def test_known_overlap_middle_fold() -> None:
    train, test = _folds(embargo=1)[1]  # test = 5..9
    assert list(test) == [5, 6, 7, 8, 9]
    # purgés avant : 3 et 4 ; après : 10 et 11 (l'étiquette de 9 couvre [9, 11]) ; embargo : 12
    assert list(train) == [0, 1, 2] + list(range(13, 20))


def test_edge_folds() -> None:
    folds = _folds(embargo=1)
    train0, test0 = folds[0]
    assert list(train0) == list(range(8, 20))  # 5 et 6 (étiquette de 4), embargo : 7
    train3, test3 = folds[3]
    assert list(test3) == [15, 16, 17, 18, 19]
    assert list(train3) == list(range(0, 13))  # 13 et 14 purgés


def test_no_test_index_in_train_and_no_label_overlap() -> None:
    t1 = np.arange(20) + 2
    for train, test in _folds(embargo=2):
        assert not set(train) & set(test)
        assert not ((train > test.max()) & (train <= t1[test].max())).any()  # purge après
        lo, hi = test.min(), test.max()
        assert not ((train <= hi) & (t1[train] >= lo)).any()  # aucune étiquette ne touche le test
        after = train[train > hi]
        assert (after > t1[test].max() + 2).all()  # embargo de 2 après la fin des étiquettes


def test_explicit_label_ends_and_zero_embargo() -> None:
    t1 = np.arange(12) + np.array([0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0])  # i = 2 va jusqu'en 7
    (train, test), *_ = purged_kfold_splits(12, 3, t1=t1, embargo=0)  # test = 0..3
    assert list(test) == [0, 1, 2, 3]
    assert list(train) == list(range(8, 12))  # l'étiquette de 2 atteint 7 : 4..7 purgés
    _, (train1, test1) = list(purged_kfold_splits(12, 3, t1=t1, embargo=0))[:2]
    assert list(test1) == [4, 5, 6, 7]
    assert 2 not in train1 and 3 in train1 and list(train1) == [0, 1, 3, 8, 9, 10, 11]  # l'étiquette de 2 recouvre 4..7 : purgée


def test_every_observation_is_tested_once_and_validation() -> None:
    tests = np.concatenate([t for _, t in _folds(embargo=0)])
    assert sorted(tests) == list(range(20))
    with pytest.raises(ValueError, match="n_splits"):
        list(purged_kfold_splits(20, 1, label_horizon=1))
    with pytest.raises(ValueError, match="t1"):
        list(purged_kfold_splits(5, 2, t1=np.array([0, 1, 0, 3, 4])))
    with pytest.raises(ValueError, match="embargo"):
        list(purged_kfold_splits(20, 4, label_horizon=1, embargo=-1))


def test_empty_training_set_raises() -> None:
    with pytest.raises(ValueError, match="entraînement vide"):
        list(purged_kfold_splits(10, 2, label_horizon=1, embargo=20))
