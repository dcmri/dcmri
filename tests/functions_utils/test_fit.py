import pytest
import numpy as np
import dcmri.functions_utils.fit as mm  

# =====================================================================
# 1. Tests for Math Utility Functions (normalize, renormalize)
# =====================================================================

def test_normalize():
    bounds = (10.0, 20.0)
    # Midpoint should be 0.5
    assert mm.normalize(15.0, bounds) == 0.5
    # Lower bound should be 0.0
    assert mm.normalize(10.0, bounds) == 0.0
    # Upper bound should be 1.0
    assert mm.normalize(20.0, bounds) == 1.0

def test_renormalize():
    bounds = (10.0, 20.0)
    # 0.5 should scale back to 15.0
    assert mm.renormalize(0.5, bounds) == 15.0
    assert mm.renormalize(0.0, bounds) == 10.0
    assert mm.renormalize(1.0, bounds) == 20.0


# =====================================================================
# 5. Tests for Loss Calculations
# =====================================================================

def test_loss():
    ypred = np.array([2.0, 4.0])
    ydata = np.array([2.0, 5.0])

    # RMS Loss calculation checking
    assert mm.loss(ypred, ydata, metric='RMS') == pytest.approx(1.0)
    
    # Check that lack of nfree raises ValueError for AIC metrics
    with pytest.raises(ValueError):
        mm.loss(ypred, ydata, metric='AIC', nfree=None)
    
    # Check AIC with proper elements
    loss_val = mm.loss(ypred, ydata, metric='AIC', nfree=10)
    assert isinstance(loss_val, float)

    loss_val = mm.loss(ypred, ydata, metric='NRMS')
    assert isinstance(loss_val, float)

    loss_val = mm.loss(ypred, ydata, metric='cAIC', nfree=10)
    assert isinstance(loss_val, float)

    with pytest.raises(ValueError):
        mm.loss(ypred, ydata, metric='cAIC', nfree=None)

    loss_val = mm.loss(ypred, ydata, metric='BIC', nfree=10)
    assert isinstance(loss_val, float)

    with pytest.raises(ValueError):
        mm.loss(ypred, ydata, metric='BIC', nfree=None)

    # Ensure incorrect metrics break safely
    with pytest.raises(ValueError):
        mm.loss(ypred, ydata, metric='UNKNOWN')



if __name__ == '__main__':
    print("Running module tests...")
    
    # Math Utility Tests
    test_normalize()
    test_renormalize()

    
    # Loss Calculation Tests
    test_loss()
    
    print("All tests passed successfully!")