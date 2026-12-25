"""SI-consistent level-road fuel model; output litres, not cost indices.

Formula/nominal parameters: Kramer et al. (2014), Appendix A,
https://arxiv.org/html/1404.4895 . Truck mass and operating weights are
experiment assumptions, not calibrated observations of the supplied network.
"""
from dataclasses import dataclass,asdict

@dataclass(frozen=True)
class FuelParameters:
    fuel_air_ratio:float=1.
    heating_kj_per_g:float=44.
    density_g_per_l:float=737.
    friction_kj_per_rev_l:float=.2
    engine_rev_per_s:float=33.
    displacement_l:float=5.
    gravity_m_per_s2:float=9.81
    drag_coefficient:float=.7
    air_density_kg_per_m3:float=1.2041
    frontal_area_m2:float=3.912
    rolling_coefficient:float=.01
    drivetrain_efficiency:float=.4
    engine_efficiency:float=.9

def fuel_components(distance_km,speed_kmh,mass_kg,drag_multiplier=1.,rolling_multiplier=1.,params=FuelParameters()):
    assert distance_km>=0 and speed_kmh>0 and mass_kg>0
    distance_m=distance_km*1000.;speed_mps=speed_kmh/3.6
    seconds=distance_m/speed_mps
    litres_per_kj=params.fuel_air_ratio/(params.heating_kj_per_g*params.density_g_per_l)
    engine_kj=params.friction_kj_per_rev_l*params.engine_rev_per_s*params.displacement_l*seconds
    # Force * metre = joule; /1000 converts joules to kilojoules.
    drag_force=.5*params.drag_coefficient*params.air_density_kg_per_m3*params.frontal_area_m2*speed_mps**2*drag_multiplier
    rolling_force=mass_kg*params.gravity_m_per_s2*params.rolling_coefficient*rolling_multiplier
    conversion=litres_per_kj/(1000*params.drivetrain_efficiency*params.engine_efficiency)
    return {'engine_l':litres_per_kj*engine_kj,'drag_l':conversion*drag_force*distance_m,'rolling_l':conversion*rolling_force*distance_m}

def nominal_parameters():return asdict(FuelParameters())
