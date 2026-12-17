import pytest
import numpy as np
from mealpy.swarm_based.PSO import OriginalPSO
from pymcdm.methods import TOPSIS
from pymcdm_reidentify.methods import STRFN
from pymcdm_reidentify.methods.strfn import _TRFN
from unittest.mock import Mock


@pytest.fixture
def setup_data():
    np.random.seed(0)
    matrix = np.random.random((10, 2))
    types = np.array([-1, 1])
    weights = np.array([0.5, 0.5])
    bounds = np.array([[0, 1], [0, 1]])
    base_method = TOPSIS()
    preference = base_method(matrix, weights, types)
    rank = base_method.rank(preference)
    stoch = OriginalPSO(epoch=10, pop_size=5)
    model = STRFN(stoch.solve, base_method, bounds, weights)
    return model, matrix, rank, weights, bounds


def test_initialization(setup_data):
    model, matrix, rank, weights, bounds = setup_data
    assert model.base is not None
    assert model.weights is not None
    assert np.array_equal(model.lb, [0, 0, 0, 0])
    assert np.array_equal(model.ub, [1, 1, 1, 1])


def test_get_fuzzy_numbers(setup_data):
    model, matrix, rank, weights, bounds = setup_data
    cores = np.array([0.5, 0.5, 0.5, 0.5])
    fuzzy_numbers = model.get_fuzzy_numbers(cores)
    assert len(fuzzy_numbers) == len(cores) // 2
    for fn in fuzzy_numbers:
        assert callable(fn)
        assert isinstance(fn, type(_TRFN(0, 0.5, 0.5, 1)))


def test_fit(setup_data):
    model, matrix, rank, weights, bounds = setup_data
    model.fit(matrix, rank, log_to=None)
    assert model.weights is not None


def test_call_after_fit(setup_data):
    model, matrix, rank, weights, bounds = setup_data
    model.fit(matrix, rank, log_to=None)
    fuzzy_numbers = model()
    assert len(fuzzy_numbers) == matrix.shape[1]
    assert all(callable(fn) for fn in fuzzy_numbers)


def test_lb_ub_correctness(setup_data):
    model, matrix, rank, weights, bounds = setup_data
    assert np.array_equal(model.lb, [0, 0, 0, 0])
    assert np.array_equal(model.ub, [1, 1, 1, 1])
    assert len(model.lb) == len(model.ub) == 4


def test_fit_with_predefined_solution(setup_data):
    model, matrix, rank, weights, bounds = setup_data
    predefined_solution = np.array([0.6, 0.4, 0.3, 0.7])
    model.method = Mock(return_value=Mock(solution=predefined_solution))
    model.fit(matrix, rank, log_to=None)
    assert np.allclose(model.cores, [0.4, 0.6, 0.3, 0.7])  # every pair of cores is sorted
    assert np.allclose(model.weights, weights)


def test_normalization_fuzzy_numbers(setup_data):
    model, matrix, rank, weights, bounds = setup_data
    cores = np.array([0.5, 0.5, 0.5, 0.5])
    fuzzy_numbers = model.get_fuzzy_numbers(cores)
    assert all(isinstance(fn, type(_TRFN(0, 0.5, 0.5, 1))) for fn in fuzzy_numbers)


def test_weights_sum_to_one_after_fit(setup_data):
    model, matrix, rank, weights, bounds = setup_data
    model.fit(matrix, rank, log_to=None)
    assert np.isclose(np.sum(model.weights), 1)


def test_fuzzy_numbers_correctness(setup_data):
    model, matrix, rank, weights, bounds = setup_data
    cores = np.array([0.5, 0.5, 0.5, 0.5])
    fuzzy_numbers = model.get_fuzzy_numbers(cores)
    for fn, lb, core, ub in zip(fuzzy_numbers, model.lb[::2], cores[::2], model.ub[1::2]):
        assert callable(fn)
        assert fn(lb) == 0
        assert fn(core) == 1
        assert fn(ub) == 0


def test_fit_and_call_consistency(setup_data):
    model, matrix, rank, weights, bounds = setup_data
    model.fit(matrix, rank, log_to=None)
    for fn, core1, core2 in zip(model(), model.cores[::2], model.cores[1::2]):
        assert np.allclose(fn(np.array([(core1 + core2) / 2])), 1)


def test_fitness(setup_data):
    model, matrix, rank, weights, bounds = setup_data
    model.fit(matrix, rank, log_to=None)
    fitness_value = model.fitness(np.array([0.5, 0.5, 0.5, 0.5]))
    assert isinstance(fitness_value, float)
    assert -1 <= fitness_value <= 1


def test_trfn_with_cores_on_bounds():
    x = np.array([0, 0.25, 0.5, 0.75, 1])
    assert np.allclose(_TRFN(0, 0, 0.5, 1)(x), [1, 1, 1, 0.5, 0])
    assert np.allclose(_TRFN(0, 0.5, 1, 1)(x), [0, 0.5, 1, 1, 1])
    assert np.allclose(_TRFN(0, 0, 1, 1)(x), 1)
