from joblib import Parallel, delayed

from tqdm import tqdm

import dcmri as dc

SEED = 52
INPUT_SAMPLE=1e4
STATES_SAMPLE = 1e4

def _test_class(cls: type[dc.Module]):
    cls.all_io(seed=SEED, sample=INPUT_SAMPLE)

    def _test_state(instance: dc.Module, state):
        instance.reset()
        try:
            instance.set(state)
        except dc.InvalidState:
            return
        try:
            data = instance.dummy_data()
        except Exception:
            print(f"Error getting dymmy data {cls.__name__} in state {state}")
            raise
        try:
            instance.run(data)
        except Exception:
            print(f"Error running {cls.__name__} in state {state}")
            raise  

    instance = cls()
    states = cls.all_states(seed=SEED, sample=STATES_SAMPLE)

    Parallel(n_jobs=-1)(
        delayed(_test_state)(instance, state) 
        for state in states
    )
    #[_test_state(instance, state) for state in tqdm(states, desc=f'Testing {cls.__name__}')]

    print(f'Successfully covered {len(states)} {cls.__name__} states!')

def test_tissue():
    for cls in [
        dc.RelaxivityGeneric,
        dc.RelaxivityArtery,
        dc.RelaxivityKidney,
        dc.RelaxivityLiver,
        dc.RelaxivityTissueX,
        dc.WaterExchangeGeneric,
        dc.WaterExchangeArtery,
        dc.WaterExchangeKidney,
        dc.WaterExchangeLiver,
        dc.WaterExchangeTissueX,
    ]:
        _test_class(cls)

def test_kinetics():
    for cls in [
        dc.Flux,
        dc.FluxInjection,
        dc.FluxTissueX,
        dc.FluxAorta,
        dc.Conc,
        dc.ConcAorta,
        dc.ConcLiver,
        dc.ConcAortaLiver,
        dc.ConcAortaPortalLiver,
        dc.ConcKidney,
        dc.ConcAortaKidneys,
        dc.ConcCortMed,
        dc.ConcTissueX,
        dc.ConcTissueLS,
    ]:
        _test_class(cls)

def test_relax():
    for cls in [
        dc.R1,
        dc.R2,
        dc.R2s,
        dc.Relax,
        dc.ConcToRelax,
    ]:
        _test_class(cls)

def test_bloch():
    for cls in [
        dc.MzInflowPrep, 
        dc.MzPrep,
        dc.MxyReadMz,
        dc.Magnetization,
    ]:
        _test_class(cls)

def test_signal():
    for cls in [
        dc.SignalToConc,
        dc.Signal,
        dc.RelaxToSignal,
        dc.ConcToSignal,
    ]:
        _test_class(cls)

def test_forward():
    for cls in [
        dc.CortMed, 
        dc.TissueLS,
        dc.TissueX,
        dc.Kidney,
        dc.Liver,
        dc.AortaLiverSplitDrug,
        dc.AortaLiverSplit,
        dc.AortaPortalLiver,
        dc.AortaLiver,
        dc.AortaKidneys,
        dc.Aorta,
    ]:
        _test_class(cls)


if __name__ == "__main__":
    test_tissue()
    test_kinetics()
    test_relax()
    test_bloch()
    test_signal()
    test_forward()
    
    print('All module coverage tests passing!')