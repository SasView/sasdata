import operator

import numpy as np
import pytest

import sasdata.quantities.si as si
import sasdata.quantities.units as units
from sasdata.quantities.quantity import Quantity, UnitError


def test_in_units_of_calculation():
    """ Just a couple of unit conversions """
    assert Quantity(1, units.meters).in_units_of(units.kilometers) == 1e-3
    assert Quantity(10, units.minutes).in_units_of(units.seconds) == 600
    assert Quantity(7, units.kilonewtons).in_units_of(units.kg_force) == pytest.approx(7000 / 9.81, abs=1)
    assert Quantity(0, units.meters).in_units_of(units.exameters) == 0


def test_unit_compounding_pow():
    """ Test units compound correctly when __pow__ is used"""
    assert (Quantity(1, units.millimeters) ** 2).in_units_of(units.square_meters) == 1e-6
    assert (Quantity(1, units.minutes) ** 3).in_units_of(units.seconds ** 3) == 60 ** 3

def test_pow_scaling():
    q2 = Quantity(1000, units.millimeters)**2
    assert q2.units.scale == 1e-6
    assert q2.value == 1e6


def test_unit_compounding_mul():
    """ Test units compound correctly when __mul__ is used"""
    assert (Quantity(4, units.minutes) * Quantity(0.25, units.hertz)).in_units_of(units.none) == 60
    assert (Quantity(250, units.volts) * Quantity(8, units.amperes)).in_units_of(units.kilowatts) == 2

def test_unit_compounding_div():
    """ Test units compound correctly when __truediv__ is used"""
    assert (Quantity(10, units.kilometers) / Quantity(2, units.minutes)
            ).in_units_of(units.meters_per_second) == pytest.approx(250/3, abs=1e-6)

    assert (Quantity(1, units.nanowebers) / (Quantity(1, units.millimeters) ** 2)).in_units_of(units.millitesla) == 1

def test_value_mul():
    """ Test value part of quantities multiply correctly"""
    assert (Quantity(1j, units.seconds) * Quantity(1j, units.watts)).in_units_of(units.joules) == -1

def test_scalar_mul():
    assert (Quantity(1, units.seconds) * 10).in_units_of(units.seconds) == 10
    assert (10 * Quantity(1, units.seconds)).in_units_of(units.seconds) == 10
    assert (1000 * Quantity(1, units.milliseconds)).in_units_of(units.seconds) == 1

def test_scalar_div():

    assert (Quantity(1, units.seconds) / 10).in_units_of(units.seconds) == 0.1
    assert (10 / Quantity(1, units.seconds)).in_units_of(units.hertz) == 10
    assert (0.001 / Quantity(1, units.milliseconds)).in_units_of(units.hertz) == 1

def test_good_add_sub():
    """ Test that adding and subtracting units works """
    assert (Quantity(1, units.seconds) + Quantity(1, units.milliseconds)).in_units_of(units.seconds) == 1.001
    assert (Quantity(1, units.seconds) - Quantity(1, units.milliseconds)).in_units_of(units.seconds) == 0.999

    assert (Quantity(1, units.inches) + Quantity(1, units.feet)).in_units_of(units.inches) == pytest.approx(13, abs=1e-8)

@pytest.mark.parametrize("unit_in, power, unit_out", [
    (units.meters**2, 1/2, units.meters),
    (units.meters**3, 1/3, units.meters),
    (units.meters**3, 2/3, units.meters**2),
    (units.meters**3, -5/3, units.meters**-5),
    (units.none, 1/10, units.none),
    (units.none, 19/17, units.none),
    (units.none, np.pi, units.none)
])
def test_good_non_integer_unit_powers(unit_in, power, unit_out):
    """ Check that we can do various square and cube root stuff if we need to,
    If dimensionless, we should be able to do arbitrary powers
    """
    assert unit_in**power == unit_out

@pytest.mark.parametrize("unit, power", [
    (units.meters, 1/2),
    (units.milliohms, 1/3),
    (units.meters, 3/2),
    (units.meters**2, 2/3)
])
def test_bad_non_integer_unit_powers(unit, power):
    """ Check that we get an error if we try and do something silly with powers"""
    with pytest.raises(units.DimensionError):
        unit**power


@pytest.mark.parametrize("unit_1", si.all_si)
@pytest.mark.parametrize("unit_2", si.all_si)
def test_mixed_quantity_add_sub(unit_1, unit_2):
    if unit_1.equivalent(unit_2):
        assert (Quantity(0, unit_1) + Quantity(0, unit_2)).in_units_of(unit_1) == 0

    else:
        with pytest.raises(UnitError):
            Quantity(1, unit_1) + Quantity(1, unit_2)

def assert_unit_ratio(u1: units.Unit, u2: units.Unit, value: float, abs=1e-9):
    """ Helper function for testing units that are multiples of each other """

    assert u1.equivalent(u2), "Units should be compatible for this test"
    assert (Quantity(1, u1) / Quantity(1, u2)).in_units_of(units.none) == pytest.approx(value, abs=abs)


def test_american_units():
    assert_unit_ratio(units.feet, units.inches, 12)
    assert_unit_ratio(units.yards, units.inches, 36)
    assert_unit_ratio(units.miles, units.inches, 63360)
    assert_unit_ratio(units.pounds_force_per_square_inch, units.pounds_force / (units.inches**2), 1, abs=1e-5)

def test_percent():
    assert Quantity(5, units.percent).in_units_of(units.none) == pytest.approx(0.05, 1e-10)

@pytest.mark.parametrize("unit_1", si.all_si)
@pytest.mark.parametrize("unit_2", si.all_si)
def test_conversion_errors(unit_1, unit_2):
    """ Test conversion errors are thrown when units are not compatible """

    if unit_1 == unit_2:
        assert Quantity(1, unit_1).in_units_of(unit_2) == 1

    else:
        with pytest.raises(UnitError):
            Quantity(1, unit_1).in_units_of(unit_2)


@pytest.mark.quantity
def test_equality():
    assert Quantity(1.0, units.angstroms) == Quantity(1.0, units.angstroms)
    assert Quantity(1.0, units.angstroms) == Quantity(0.1, units.nanometers)
    assert Quantity(1.0, units.angstroms) != Quantity(0.1, units.angstroms)
    assert Quantity(1.0, units.angstroms) == Quantity(1.0e-10, units.meters)


# Each ordering operator, with the set of comparison outcomes (-1: less than, 0: equal, 1: greater than)
# for which it should return True
ordering_operators = [
    (operator.lt, {-1}),
    (operator.le, {-1, 0}),
    (operator.gt, {1}),
    (operator.ge, {0, 1}),
]


@pytest.mark.quantity
@pytest.mark.parametrize("op, true_for", ordering_operators)
@pytest.mark.parametrize("value_1, units_1, value_2, units_2, outcome", [
    (1, units.meters, 1500, units.millimeters, -1),
    (1, units.meters, 1000, units.millimeters, 0),
    (1, units.kilometers, 999, units.meters, 1),
    (1, units.kilometers, 1000, units.meters, 0),
    (1, units.angstroms, 0.1, units.nanometers, 0),
    (2, units.angstroms, 0.1, units.nanometers, 1),
    (1, units.hours, 59, units.minutes, 1),
    (1, units.hours, 60, units.minutes, 0),
    (1, units.inches, 1, units.feet, -1),
    (1, units.feet, 12, units.inches, 0),
    (-1, units.meters, -2, units.meters, 1),
])
def test_ordering_converts_units(op, true_for, value_1, units_1, value_2, units_2, outcome):
    assert op(Quantity(value_1, units_1), Quantity(value_2, units_2)) == (outcome in true_for)


@pytest.mark.quantity
def test_ordering_symbols():
    smaller, larger = Quantity(1.0, units.meters), Quantity(1500.0, units.millimeters)
    assert smaller < larger
    assert smaller <= larger
    assert larger > smaller
    assert larger >= smaller


@pytest.mark.quantity
def test_ordering_derived_quantities():
    area_1 = Quantity(1.0, units.meters) * Quantity(2.0, units.meters)
    area_2 = Quantity(1500.0, units.millimeters) * Quantity(1.0, units.meters)
    assert min(area_1, area_2) is area_2
    assert max(area_1, area_2) is area_1


@pytest.mark.quantity
@pytest.mark.parametrize("op, expected", [
    (operator.lt, [True, False, False]),
    (operator.le, [True, True, False]),
    (operator.gt, [False, False, True]),
    (operator.ge, [False, True, True]),
])
def test_ordering_arrays(op, expected):
    a = Quantity(np.array([1.0, 2.0, 3.0]), units.meters)
    b = Quantity(np.array([1500.0, 2000.0, 2500.0]), units.millimeters)
    assert np.array_equal(op(a, b), expected)


@pytest.mark.quantity
@pytest.mark.parametrize("values_1, units_1, values_2, units_2, expected", [
    ([5.0, 60.0], units.minutes, [1.0, 1.0], units.hours, [True, False]),
    ([[1.0, 4.0], [2.0, 3.0]], units.kilometers, [[2000.0, 3000.0], [2000.0, 3000.0]], units.meters,
     [[True, False], [False, False]]),
    ([[1.0, 4.0], [2.0, 3.0]], units.meters, [[500.0, 5000.0], [2500.0, 2500.0]], units.millimeters,
     [[False, True], [True, False]]),
])
def test_ordering_array_shapes_and_units(values_1, units_1, values_2, units_2, expected):
    a = Quantity(np.array(values_1), units_1)
    b = Quantity(np.array(values_2), units_2)
    assert np.array_equal(a < b, expected)


@pytest.mark.quantity
@pytest.mark.parametrize("op", [operator.lt, operator.le, operator.gt, operator.ge])
@pytest.mark.parametrize("units_1, units_2", [
    (units.meters, units.seconds),
    (units.seconds, units.hertz),
    (units.volts, units.amperes),
    (units.watts, units.joules),
    (units.meters, units.none),
])
def test_ordering_incompatible_units(op, units_1, units_2):
    with pytest.raises(UnitError):
        op(Quantity(1.0, units_1), Quantity(1.0, units_2))


@pytest.mark.quantity
@pytest.mark.parametrize("op", [operator.lt, operator.le, operator.gt, operator.ge])
@pytest.mark.parametrize("other", [5, 5.0, None, "5"])
def test_ordering_non_quantity(op, other):
    with pytest.raises(TypeError):
        op(Quantity(1.0, units.meters), other)


@pytest.mark.quantity
def test_explicit_format():
    value = Quantity(1.0, units.electronvolts)
    assert value.explicitly_formatted("J") == "1.602176634e-19 J"
    assert value.explicitly_formatted("N m") == "1.602176634e-19 N m"
    assert value.explicitly_formatted("m N") == "1.602176634e-19 m N"
    assert value.explicitly_formatted("m kilogram m / hour / year") == "1.8201532008477443e-08 m kilogram m / hour / year"
