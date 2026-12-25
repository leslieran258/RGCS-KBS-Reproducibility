"""Canonical Arc simulator with explicit SI fuel and common cost conversion."""
from arc_simulator import ArcSimulator
from physical_fuel import fuel_components

class PhysicalArcSimulator(ArcSimulator):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.fuel_cost_per_l=.1  # normalized cost units/L; not a market price
        self.fuel_liters=0.;self.saved_liters=0.;self.engine_liters=0.;self.drag_liters=0.;self.rolling_liters=0.
    def travel_cost(self,distance_km,speed_kmh,mass_kg,eta):
        parts=fuel_components(distance_km,speed_kmh,mass_kg,getattr(self,'drag_multiplier',1.),getattr(self,'rolling_multiplier',1.))
        saving=parts['drag_l']*eta
        litres=parts['engine_l']+parts['drag_l']+parts['rolling_l']-saving
        self.engine_liters+=parts['engine_l'];self.drag_liters+=parts['drag_l']-saving;self.rolling_liters+=parts['rolling_l']
        self.fuel_liters+=litres;self.saved_liters+=saving
        return self.fuel_cost_per_l*litres,self.fuel_cost_per_l*saving
