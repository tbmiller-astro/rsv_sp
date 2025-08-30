import numpy as np
from astropy.io import fits
import yaml
import equinox as eqx
import jax.numpy as jnp
import sedpy
from dsps.cosmology import age_at_z, DEFAULT_COSMOLOGY, CosmoParams
from dsps.data_loaders import SSPData, load_ssp_templates
from typing import Iterable
from pysersic.rendering import EmulatorFourierRenderer

def load_file(input_dict):
    if 'ext' in input_dict.keys():
        file_name = input_dict['file']
        ext = input_dict['ext']
    else:
        file_name = input_dict['file']
        ext = None
         
    if file_name[-4:] == 'fits':
        hdu = fits.open(file_name)
        if ext is None:
            ext_use = 0
        else:
            ext_use = ext
        data = hdu[ext_use].data
    
    elif file_name[-3:] == 'npy':
        if ext is None:
            data = np.load(file_name)
        else:
            data_raw = np.load(file_name, allow_pickle=True)[()]
            data = data_raw[ext]
    else:
        raise NotImplementedError('Currently only npy and fits data supported')
    return jnp.asarray( data.astype('float32') )


batched_params = ['img','rms','F_psf','transmission']

class GalaxyConfig(eqx.Module):
    gal_id: int = eqx.field(static=True)
    output_dir: str = eqx.field(static = True)
    z: float
    cosmo: CosmoParams

    time_bin_edges: jnp.ndarray
    time_bins: jnp.ndarray
    ssp_data_loc: str = eqx.field(static = True)
    ssp_data: SSPData

    im_shape: Iterable['int']
    filter_list: Iterable['FilterObs']
    batched_filter_dict: dict
    renderer: EmulatorFourierRenderer
    zpt: float

    def __init__(self, config_dict: dict):
        self.gal_id = config_dict['gal_id']
        self.output_dir = config_dict['output_dir']
        self.z = config_dict['z']

        if 'cosmo_params' in config_dict.keys():
            self.cosmo = CosmoParams(**config_dict['cosmo_params'])
        else:
            self.cosmo = DEFAULT_COSMOLOGY

        print (self.cosmo)

        self.ssp_data_loc = config_dict['ssp_data_loc']
        self.ssp_data = load_ssp_templates(self.ssp_data_loc)
        self.time_bin_edges = jnp.asarray(config_dict['time_bin_edges'])

        time_bins = []
        t_obs = age_at_z(self.z, *self.cosmo)[0]
        time_bin_edges = self.time_bin_edges
        z_max = 15.

        for i in range(len(time_bin_edges)):
            if i == 0:
                time_bins.append([0,time_bin_edges[0]])
            else:
                time_bins.append([time_bin_edges[i-1],time_bin_edges[i]])
        time_bins.append([time_bin_edges[-1], float(t_obs - age_at_z(z_max, *self.cosmo)[0])])
        self.time_bins = jnp.asarray(time_bins)

        self.zpt = config_dict['zpt']
        self.filter_list = []
        for filter_dict in config_dict['data']:
            self.filter_list.append(FilterObs(filter_dict, self.ssp_data.ssp_wave))
        self.im_shape = self.filter_list[0].img.shape

        self.batched_filter_dict = {}
        for param in batched_params:
            param_list = []
            for mod in self.filter_list:
                param_list.append(getattr(mod, param))
            self.batched_filter_dict[param] = jnp.stack(param_list)

        #A pysersic renderer with a dummy psf to be used for rendering in Fourier space
        self.renderer = EmulatorFourierRenderer(self.im_shape, np.ones((10,10)))

class FilterObs(eqx.Module):
    filter_name: str =  eqx.field(static = True)
    img: jnp.ndarray
    rms: jnp.ndarray
    F_psf: jnp.ndarray
    transmission: jnp.ndarray
    def __init__(self, filter_dict: dict, wave_interp: jnp.array):
        self.filter_name = filter_dict['filter']
        self.img = load_file(filter_dict['img'] )
        self.rms = load_file(filter_dict['rms'] )
        psf = load_file(filter_dict['psf'] )

        renderer = EmulatorFourierRenderer(self.img.shape, psf)
        self.F_psf = renderer.PSF_fft
        filter_cur = sedpy.observate.load_filters([self.filter_name,])[0]
        self.transmission = jnp.interp(wave_interp, filter_cur.wavelength, filter_cur.transmission)


def load_config_file(config_loc : str, return_dict: bool = False):
    with open(config_loc,'r') as f:
        config_dict = yaml.safe_load(f)
        config = GalaxyConfig(config_dict)
    
    if return_dict:
        return config, config_dict
    else:
        return config