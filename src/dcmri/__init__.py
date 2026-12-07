from dcmri.functions_utils.const import (
    ca_conc,
    ca_std_dose,
    r2s,
    r1,
    r2,
    r2sq,
    T1,
    T2,
    T2s,
    PD,
    perfusion,
)
from dcmri.functions_utils.convolution import (
   conv,
   stepconv,
   expconv,
   biexpconv,
   nexpconv,
   deconv,
   convmat,
   invconvmat,
)
from dcmri.functions_utils.function_fetch import (
    fetch,
    clear_cache,
    download_all,
)
from dcmri.functions_utils.function_load import (
    load_tristan_humans,
    load_tristan_human_subjects,
    load_tristan_rats,
    load_kruk,
    load_minipig,
)
from dcmri.functions_utils.misc import (
    sample,
    add_noise,
    mle_rice,
    describe,
)
from .core.quantity import (
    all_quantities,
    all_groups,
    all_tissues,
    all_compartments,
    print_quantities,
    quantity_data,
)
from .core.sequences import (
    get_sequence,
    all_sequences,
    all_contrast_agents,
    sequence_channels,
    sequence_readout_pulses,
    sequence_readout_time,
    sequence_repetition_time,
    sequence_acquisition_times,
)
from dcmri.functions_kinetics.functions_blocks import (
    res_trap,
    res_pass,
    res_comp,
    res_plug,
    res_chain,
    res_step,
    res_free,
    res_ncomp, 

    prop_trap,
    prop_pass,
    prop_comp,
    prop_plug,
    prop_chain,
    prop_step,
    prop_free,
    prop_ncomp,

    conc, # TODO: remove, replace by new module Conc()
    conc_trap,
    conc_pass,
    conc_comp,
    conc_bicomp,
    conc_plug,
    conc_chain,
    conc_pfcomp,
    conc_step,
    conc_free,
    conc_ncomp,
    conc_nscomp,
    conc_mmcomp,
    conc_2cxm,

    flux, # TODO: remove, replace by new module Flux()
    flux_trap,
    flux_pass,
    flux_comp,
    flux_bicomp,
    flux_plucom,
    flux_plug,
    flux_chain,
    flux_step,
    flux_pfcomp,
    flux_free,
    flux_ncomp,
    flux_nscomp,
    flux_mmcomp,
    flux_2cxm,
)
from dcmri.functions_kinetics.functions_tissue import (
    conc_tissue_u,
    conc_tissue_fx,
    conc_tissue_nx,
    conc_tissue_nxp,
    conc_tissue_wv,
    conc_tissue_hfu,
    conc_tissue_hf,
    conc_tissue_2cu,
    conc_tissue_2cx,

    flux_tissue_u,
    flux_tissue_nx,
    flux_tissue_nxp,
    flux_tissue_fx,
    flux_tissue_wv,
    flux_tissue_hfu,
    flux_tissue_hf,
    flux_tissue_2cu,
    flux_tissue_2cx,
)
from dcmri.functions_kinetics.functions_liver import (
    # conc_liver_1i_ec_d,
    conc_liver_1i_ec,
    conc_liver_1i_ec_hf,
    conc_liver_1i_ic,
    conc_liver_1i_ic_nsu,
    conc_liver_1i_ic_nse,
    conc_liver_1i_ic_nsue,
    conc_liver_1i_ic_hf,
    conc_liver_1i_ic_hf_nsu,
    conc_liver_1i_ic_hf_nse,
    conc_liver_1i_ic_hf_nsue,
    conc_liver_1i_ic_u,
    conc_liver_1i_ic_u_nsu,
    conc_liver_1i_ick,
    conc_liver_1i_ick_nsu,
    # conc_liver_1i_ic_hfd,
    # conc_liver_1i_ic_hfd_nsu,
    # conc_liver_1i_ic_hfd_nse,
    # conc_liver_1i_ic_hfd_nsue,
    # conc_liver_1i_ic_hfdu,
    # conc_liver_1i_ic_hfdu_nsu,
    conc_liver_2i_ec_hf,
    conc_liver_2i_ec,
    conc_liver_2i_ic_hf,
    conc_liver_2i_ic_hf_nse,
    conc_liver_2i_ic_hf_nsu,
    conc_liver_2i_ic_hf_nsue,
    conc_liver_2i_ic,
    conc_liver_2i_ic_nse,
    conc_liver_2i_ic_nsu,
    conc_liver_2i_ic_nsue,
    conc_liver_2i_ic_u,
    conc_liver_2i_ic_u_nsu,
)
from dcmri.functions_kinetics.functions_kidney import (
    conc_kidney_2cf,
    conc_kidney_2pf,
    conc_kidney_cpf,
    conc_kidney_ccf,
    conc_kidney_pcf,
    conc_kidney_pccf,
    conc_kidney_hf,
    conc_kidney_fn,
    conc_kidney_2cfu,
    conc_kidney_2pfu,
    conc_kidney_hfu,
    conc_kidney_cm9,
)
from dcmri.functions_kinetics.functions_aorta import ( 
    flux_aorta,
)
from dcmri.functions_kinetics.functions_inv import (
    linfit_2cfm
)
from dcmri.functions_kinetics.functions_input import (
    ca_injection
)

from dcmri.functions_relaxivity import (
   relax_t2s,
   relax_t2,
   relax_t1,
   conc_t1,
)
from dcmri.functions_bloch.mz import (
    Mz_ss, 
    Mz_ss_spgr, 
    Mz_ss_pr_spgr,
    Mz_ss_k0_pr_spgr,
    Mz_ss_spgri,
    Mz_prop,
    Mz_prop_pr_spgr,
)
from dcmri.functions_bloch.mz_vectorized import (
    Mz_ss_vectorized,
    Mz_ss_spgr_vectorized,
    Mz_ss_pr_spgr_vectorized,
    Mz_ss_k0_pr_spgr_vectorized,
    Mz_ss_spgri_vectorized,
    Mz_prop_vectorized,
    Mz_prop_spgr_vectorized,
    Mz_prop_pr_spgr_vectorized,
)
from dcmri.functions_bloch.mz_dyn import (
    Mz_wrapper_k_all,
    Mz_dyn,
    Mz_dyn_spgr,
    Mz_dyn_pr_spgr,
    Mz_dyn_ss,
    Mz_dyn_ss_pr_spgr,
    Mz_dyn_ss_spgr,
    Mz_dyn_ss_spgri, 
    Mz_dyn_se,
)
from dcmri.functions_bloch.mz_dyn_k0 import (
    Mz_wrapper_k0,
    Mz_dyn_k0,
    Mz_dyn_k0_spgr,
    Mz_dyn_k0_pr_spgr,
    Mz_dyn_ss_k0,
    Mz_dyn_ss_k0_pr_spgr,
    Mz_dyn_ss_k0_spgr,
    Mz_dyn_ss_k0_spgri,
    Mz_dyn_k0_se,
)
from dcmri.functions_bloch.mxy import (
    mz_readout,
    mz_readout_wrapper,
)
from dcmri.functions_signal import (
    signal_rice, 
)
from dcmri.functions_inverse import (
    estimate_bat,
    conc_dce,
    conc_dsc,
    conc_ss,
    conc_dce_lin,
    vfa_nonlinear,
    vfa_linear,
)
from dcmri.functions_dro.functions_aif import (
    aif_parker,
    aif_tristan,
    aif_tristan_rat,
)
from dcmri.functions_dro.phantoms import (
    shepp_logan,
)
from .core.quantity import (
    Qty
)
from dcmri.core.module import (
    Module,
    InvalidState,
)
from dcmri.modules_tissues.modules_generic import (
    RelaxivityGeneric,
    WaterExchangeGeneric,
)
from dcmri.modules_tissues.modules_tissue_x import (
    KineticsTissueX,
    RelaxivityTissueX,
    WaterExchangeTissueX,
)
from dcmri.modules_tissues.modules_liver import (
    RelaxivityLiver,
    WaterExchangeLiver,
)
from dcmri.modules_tissues.modules_kidney import (
    RelaxivityKidney,
    WaterExchangeKidney,
)
from dcmri.modules_tissues.modules_artery import (
    RelaxivityArtery,
    WaterExchangeArtery,
)
from dcmri.modules_kinetics_flux import (
    Flux,
    FluxInjection,
    FluxAorta,
    FluxTissueX
)
from dcmri.modules_kinetics_conc import (
    Conc,
    ConcAorta,
    ConcAortaKidneys,
    ConcAortaLiver,
    ConcAortaPortalLiver,
    ConcLiver,
    ConcKidney,
    ConcCortMed,
    ConcTissueX,  
    ConcTissueLS, 
)
from dcmri.modules_relaxivity import (
    R1,
    R2,
    R2s,
    Relax,
    ConcToRelax,
)

from dcmri.modules_bloch import (
    MzInflowPrep,
    MzPrep,
    MxyReadMz,
    Magnetization,
)
from dcmri.modules_signal import (
    Signal,
    RelaxToSignal,
    ConcToSignal,
)
from dcmri.modules_signal_to_conc import (
    SignalToConc
)

# # Forward Models
from dcmri.modules_forward.aorta import Aorta
# from dcmri.modules_forward.liver import Liver
# from dcmri.modules_forward.kidney import Kidney
# from dcmri.modules_forward.cort_med import CortMed
# from dcmri.modules_forward.tissue_x import TissueX
# from dcmri.modules_forward.tissue_ls import TissueLS
from dcmri.modules_forward.aorta_liver import AortaLiver
# from dcmri.modules_forward.aorta_liver_drug import AortaLiverDrug
from dcmri.modules_forward.aorta_liver_split import AortaLiverSplit
# from dcmri.modules_forward.aorta_liver_split_drug import AortaLiverSplitDrug
from dcmri.modules_forward.aorta_portal_liver import AortaPortalLiver
from dcmri.modules_forward.aorta_kidneys import AortaKidneys

# # Inverse models
# from dcmri.modules_inverse.aorta import InverseAorta
# from dcmri.modules_inverse.aorta_liver import InverseAortaLiver
# from dcmri.modules_inverse.aorta_portal_liver import InverseAortaPortalLiver
# from dcmri.modules_inverse.aorta_kidneys import InverseAortaKidneys
# from dcmri.modules_inverse.aorta_liver_drug import InverseAortaLiverDrug
# from dcmri.modules_inverse.aorta_liver_split import InverseAortaLiverSplit
# from dcmri.modules_inverse.aorta_liver_split_drug import InverseAortaLiverSplitDrug
# from dcmri.modules_inverse.liver import InverseLiver
# from dcmri.modules_inverse.kidney import InverseKidney
# from dcmri.modules_inverse.cort_med import InverseCortMed
# from dcmri.modules_inverse.tissue_x import InverseTissueX
# from dcmri.modules_inverse.tissue_ls import InverseTissueLS


# from dcmri.modules_dro import (
#     Parker,
# )