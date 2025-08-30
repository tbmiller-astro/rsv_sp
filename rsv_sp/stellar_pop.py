import numpy as np
import jax.numpy as jnp
from dsps import load_ssp_templates, load_transmission_curve
from dsps.cosmology import age_at_z, DEFAULT_COSMOLOGY as cosmo
from dsps import calc_rest_sed_sfh_table_lognormal_mdf
from dsps.dust.att_curves import calzetti00_k_lambda,power_law_vband_norm, _frac_transmission_from_k_lambda

def get_sfh_sed_info(z_obs, age_lims, SFR, logZ, ssp_data, t_eps = 1e-3, logZ_scatter = 0.1):
    t_obs = age_at_z(z_obs, *cosmo)
    t_low = t_obs - age_lims[1]
    t_hi = t_obs  - age_lims[0]
    gal_t_table =  jnp.array([t_low - t_eps, t_low, t_hi, t_hi + t_eps]).squeeze()
    gal_sfr_table = jnp.array([0.,SFR,SFR,0.])
    sed_info = calc_rest_sed_sfh_table_lognormal_mdf(
        gal_t_table, gal_sfr_table, logZ, logZ_scatter,
        ssp_data.ssp_lgmet, ssp_data.ssp_lg_age_gyr, ssp_data.ssp_flux, t_obs)
    return sed_info

def get_dust_atten(wave, Av, dust_index):
    k_total = calzetti00_k_lambda(wave/1.e4)*power_law_vband_norm(wave/1.e4,dust_index)
    f_trans = _frac_transmission_from_k_lambda(k_total, Av)
    return f_trans

def get_rest_sed(z_obs, age_lims, SFR, logZ,Av, dust_index, ssp_data, t_eps = 1e-3, logZ_scatter = 0.1):
    rest_sed_info = get_sfh_sed_info(z_obs, age_lims, SFR, logZ,ssp_data, t_eps = t_eps, logZ_scatter = logZ_scatter)
    f_trans = get_dust_atten(ssp_data.ssp_wave, Av,dust_index)
    return rest_sed_info.rest_sed*f_trans