"""Noise-limited scalar link budget. No decoder, PER or rate inference."""
import math
K_B=1.380649e-23


def calculate(*,pathloss_db,tx_power_dbm,tx_gain_dbi,rx_gain_dbi,additional_loss_db,
              bandwidth_hz,noise_figure_db,reference_temperature_k):
    values=(pathloss_db,tx_power_dbm,tx_gain_dbi,rx_gain_dbi,additional_loss_db,
            bandwidth_hz,noise_figure_db,reference_temperature_k)
    if not all(math.isfinite(x) for x in values):raise ValueError('Finite budget inputs required')
    if bandwidth_hz<=0 or reference_temperature_k<=0 or noise_figure_db<0 or additional_loss_db<0:
        raise ValueError('Positive bandwidth/temperature and nonnegative NF/loss required')
    thermal=10*math.log10(K_B*reference_temperature_k*bandwidth_hz)+30
    noise=thermal+noise_figure_db
    received=tx_power_dbm+tx_gain_dbi+rx_gain_dbi-pathloss_db-additional_loss_db
    return dict(received_power_dbm=received,thermal_noise_dbm=thermal,
                equivalent_input_noise_dbm=noise,noise_limited_snr_db=received-noise)
