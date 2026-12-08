import numpy as np
from scipy.integrate import trapezoid

import dcmri as dc

from dcmri.functions_kinetics import utils
from dcmri.functions_kinetics.inv import _params_2cfm


def test_flux_aorta():
    Jv = np.arange(10)
    j = dc.flux_aorta(Jv, dt=3, heartlung={'model': 'pfcomp', 'params': {'T':2, 'D':0.2}})
    j = dc.flux_aorta(Jv, dt=3, heartlung={'model': 'pfcomp', 'params': {'T':2, 'D':0.2}}, max_it=1)

def test_ca_injection():

    weight = 70
    conc = 0.5
    t0 = 5
    dose = 0.2
    rate = 3
    dt = 0.1

    t = np.arange(0, 20, dt)
    j = dc.ca_injection(t, weight, conc, dose, rate, t0)

    assert np.around(np.sum(j)*dt) == np.around(weight*dose*conc)

    # Test exceptions
    try:
        j = dc.ca_injection(t, 0*weight, conc, dose, rate, t0)
    except:
        assert True
    else:
        assert False

    try:
        j = dc.ca_injection(t, weight, conc, 0.01*dose, rate, t0)
    except:
        assert True
    else:
        assert False



def test_linfit_2cfm():
    nx, nt = 3, 5
    imgs = np.arange(nx * nt).reshape((nx, nt))
    aif = np.ones(nt)
    time = np.arange(nt)
    fir, pars = dc.linfit_2cfm(imgs, aif, time)

    _params_2cfm([1, 1, 1, 1])
    _params_2cfm([1, 3, 1, 1])
    _params_2cfm([0, 1, 1, 1])
    _params_2cfm([0, 0, 1, 1])
    _params_2cfm([1, 0, 1, 1])


# Helper functions not exposed
def tfib(n, tmax=1.0):
    t = np.empty(n)
    t[0] = 0
    t[1] = 1
    t[2] = 2
    k=3
    while k<n:
        t[k]=t[k-1]+t[k-2]
        k+=1
    return tmax*t/t.max()


def test_ddelta():
    t = [0,2,3,4]
    h = utils.ddelta(-1, t)
    assert np.array_equal(h, [0,0,0,0])
    h = utils.ddelta(5, t)
    assert np.array_equal(h, [0,0,0,0])
    h = utils.ddelta(0, t)
    assert np.array_equal(h, [1,0,0,0])
    assert trapezoid(h,t) == 1
    h = utils.ddelta(1, t)
    assert np.abs(trapezoid(h,t)-1) < 1e-12
    h = utils.ddelta(2, t)
    assert np.abs(trapezoid(h,t)-1) < 1e-12
    h = utils.ddelta(3.5, t)
    assert np.abs(trapezoid(h,t)-1) < 1e-12
    h = utils.ddelta(4, t)
    assert np.abs(trapezoid(h,t)-1) < 1e-12

    # Check that this is a unit for the dc.
    t = tfib(10, 30)
    h = utils.ddelta(0,t)
    f = np.exp(-t/30)/30
    g = dc.conv(f, h, t)
    assert np.linalg.norm(g[1:]-f[1:])/np.linalg.norm(f[1:]) < 1e-2

def test_dstep():
    t = [0,2,3,4]
    h = utils.dstep(0, 4, t)
    assert np.array_equal(h, [0.25,0.25,0.25,0.25])
    assert np.abs(trapezoid(h,t)-1) < 1e-12
    h = utils.dstep(0.5, 3.5, t)
    assert np.abs(trapezoid(h,t)-1) < 1e-12
    t = [0,1,2,3]
    h = utils.dstep(0.5, 2.5, t)
    assert np.array_equal(h, [0.2,0.4,0.4,0.2])
    assert np.abs(trapezoid(h,t)-1) < 1e-12
    t = [-1,0,1,2]
    h = utils.dstep(0.5, 2.5, t)
    assert np.array_equal(h, [0, 0.25, 0.5, 0.5])
    assert np.abs(trapezoid(h,t)-1) < 1e-12
    t = [1,2,3,4]
    h = utils.dstep(0.5, 2.5, t)
    assert np.array_equal(h, [0.5, 0.5, 0.25, 0])
    assert np.abs(trapezoid(h,t)-1) < 1e-12

def test_ddist():
    t = [0,2,3,4]
    h = utils.ddist([1/3,1/3,1/3], [0,2,3,4], t)
    assert np.abs(trapezoid(h,t)-1) < 1e-12
    t = [0,1,2,3]
    h = utils.ddist([1/3,1/3,1/3], [0,1,2,3], t)
    assert np.array_equal(h, [1/3,1/3,1/3,1/3])
    assert np.abs(trapezoid(h,t)-1) < 1e-12
    h = utils.ddist([0.25,0.5,0.25], [0,1,2,3], t)
    assert np.abs(trapezoid(h,t)-1) < 1e-12




if __name__ == "__main__":
    test_ddelta()
    test_dstep()
    test_ddist()

    test_ca_injection()
    test_flux_aorta()
    
    print('All lib tests passed!!')
