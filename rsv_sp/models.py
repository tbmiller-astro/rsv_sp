import numpyro
import numpyro.distributions as dist
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from pysersic import rendering
from dsps import calc_obs_mag
from dsps.cosmology import DEFAULT_COSMOLOGY as cosmo
from astropy.cosmology import WMAP9
from jax.scipy.special import logsumexp

import load_data
import stellar_pop


def get_fluxes(intr_spec, transmission, config):
      mag = calc_obs_mag(config.ssp_data.ssp_wave,intr_spec, config.ssp_data.ssp_wave,transmission, config.z, *config.cosmo)
      flux = 10**( (mag - config.zpt)/-2.5 )
      return flux

def conv_inv_fft(F_im, psf_fft, im_shape):
      im = jnp.fft.irfft2(F_im * psf_fft, s= im_shape)
      return im