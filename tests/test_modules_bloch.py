from tqdm import tqdm
import numpy as np

import matplotlib.pyplot as plt

import dcmri as dc



def test_mzprep_exceptions():
    try:
        mz = dc.MzPrep().set({'sequence':'3D-SPGR-SS'})
        data = mz.dummy_data(nc=2) | {'Kw':np.ones((3,3))}
        mz.run(data)
    except:
        pass
    else:
        assert False

    try:
        mz = dc.MzPrep().set({'sequence':'3D-SPGR-SS'})
        data = mz.dummy_data(nc=2) | {'R1':np.ones(3)}
        mz.run(data)
    except:
        pass
    else:
        assert False

    try:
        mz = dc.MzPrep().set({'sequence':'3D-SPGR-SS', 'inflow':'pool'})
        data = mz.dummy_data(nc=2) | {'R1i':np.ones(3)}
        mz.run(data)    
    except:
        pass
    else:
        assert False

    try:
        mz = dc.MzPrep().set({'sequence':'3D-SPGR-SS', 'inflow':'pool'})
        data = mz.dummy_data(nc=2) | {'Fwi':np.ones(3)}
        mz.run(data)   
    except:
        pass
    else:
        assert False



def test_mzprep_function():
    state = {'sequence': '3D-IR-SPGR', 'inflow': 'none'}
    mz = dc.MzPrep().set(state) # data = mz._dummy_data()
    nR = 50
    dt = 0.1
    data = mz.dummy_data() | {
        # Relaxation rates
        'tR': dt * np.arange(nR),
        'R1i': 0.65 * np.ones(nR),
        'R1': 0.65 * np.ones(nR),
        # Seq params
        'FA': 15,
        'TR': 0.005,
        'TD': 0.5,
        'TP': 0.001,
        'Nph': 128,
        # Tissue props
        'B1corr': 1,
        'vw': 1,
        'me': 1,
        'Fwi': 10,
        'Kw': 10,
    }
    result = mz.run(data)

    plt.plot(result['tMz'].flatten(), result['Mz'].flatten())
    plt.close()
    # plt.show()


if __name__ == "__main__":
    test_mzprep_exceptions()
    test_mzprep_function()

    print('All magnetization tests passing!')