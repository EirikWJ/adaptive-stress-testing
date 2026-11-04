from types import SimpleNamespace

import numpy as np

from sim.marast.marastPath import MARAST_ROOT, REPO_ROOT
from sim.marast.adversaryShip import AdversaryShipModel
from sim.marast.movingObject import MovingObjectModel

from env_wrappers.multiship_env.env import AssetInfo, ShipAsset, MultiShipEnv
from simulator.ship_in_transit.sub_systems.ship_model import ShipConfiguration, SimulationConfiguration, ShipModel
from simulator.ship_in_transit.sub_systems.ship_engine import MachinerySystemConfiguration, MachineryMode, MachineryModeParams, MachineryModes, SpecificFuelConsumptionBaudouin6M26Dot3, SpecificFuelConsumptionWartila6L26
from simulator.ship_in_transit.sub_systems.LOS_guidance import LosParameters
from simulator.ship_in_transit.sub_systems.obstacle import PolygonObstacle
from simulator.ship_in_transit.sub_systems.controllers import ThrottleControllerGains, HeadingControllerGains
from simulator.ship_in_transit.sub_systems.wave_model import WaveModelConfiguration
from simulator.ship_in_transit.sub_systems.current_model import CurrentModelConfiguration
from simulator.ship_in_transit.sub_systems.wind_model import WindModelConfiguration
from simulator.ship_in_transit.utils import check_condition
from utils.get_path import get_ship_route_path, get_map_path
from utils.prepare_map import get_gdf_from_gpkg, get_polygon_from_gdf

# Two-ship scenario for MAR-AST's Ship in Transit simulator.
# Ship, machinery and environment values are the ones used in
# external/MAR-AST/test_beds/ship_simu_test/test_double_ship_map.py


def get_map_file(mapName):  # Our own maps/ folder first, then MAR-AST's data/map/
    ownMap = REPO_ROOT / "maps" / mapName
    return str(ownMap) if ownMap.is_file() else get_map_path(MARAST_ROOT, mapName)


def load_route(route):
    ''' Waypoints as an array with columns north, east. route is either waypoints written in
        the parameter file ([[north, east], ...]), or a route file in our routes/ folder or
        in MAR-AST's data/route/.
    '''
    if not isinstance(route, str):
        return np.atleast_2d(np.array(route, dtype=float))
    ownRoute = REPO_ROOT / "routes" / route
    return np.atleast_2d(np.loadtxt(ownRoute if ownRoute.is_file() else get_ship_route_path(MARAST_ROOT, route)))


def get_point_along_route(route, fraction):  # (north, east) at a fraction of the route's length
    legLengths = np.hypot(*np.diff(route, axis=0).T)
    distance = fraction*legLengths.sum()
    for (start, end), legLength in zip(zip(route[:-1], route[1:]), legLengths):
        if distance <= legLength:
            return start + (end - start)*distance/legLength
        distance -= legLength
    return route[-1]


def has_fixed_start(freeParams):  # "start": {"north", "east", "heading_deg"} instead of "random" (the default)
    return isinstance(freeParams.get("start", "random"), dict)


def get_start_area_center(freeParams, ownRoute):  # start_center [north, east] if given, else a point along the own route
    if "start_center" in freeParams:
        return tuple(float(x) for x in freeParams["start_center"])
    return tuple(get_point_along_route(ownRoute, freeParams["start_route_fraction"]))


def is_on_open_water(map_obj, north, east, clearance):  # MAR-AST's checks use ship_length/2 as margin, so pass 2x the clearance
    return not (check_condition.is_grounding(map_obj, [north, east], 2*clearance)
                or check_condition.is_pos_outside_horizon(map_obj, [north, east], 2*clearance))


def is_far_from_own_ship(freeParams, ownRoute, north, east):
    # min_start_distance [m] from the own ship's start (the first waypoint of its route). Closer
    # starts can collide within an action or two, whatever the solver does. Missing: 0
    return np.hypot(north - ownRoute[0][0], east - ownRoute[0][1]) >= freeParams.get("min_start_distance", 0)


def sample_free_start(freeParams, startSeed, map_obj, ownRoute):
    ''' (north, east, yaw) for the free adversary. With a fixed start, the start from the
        parameter file (startSeed is not used). Otherwise random, the same for the same
        startSeed: uniform within start_radius m of the start area center, inside the map,
        at least land_clearance m from land and at least min_start_distance m from the own
        ship's start, with a uniform heading. A start seed whose first draw already meets
        these gives the same start as without the conditions.
    '''
    if has_fixed_start(freeParams):
        start = freeParams["start"]
        north, east = float(start["north"]), float(start["east"])
        if not is_on_open_water(map_obj, north, east, freeParams["land_clearance"]):
            raise ValueError(f'The fixed adversary start ({north}, {east}) is on land, outside the map or closer than land_clearance to land')
        if not is_far_from_own_ship(freeParams, ownRoute, north, east):
            raise ValueError(f'The fixed adversary start ({north}, {east}) is closer than min_start_distance to the own ship\'s start')
        return north, east, float(np.deg2rad(start["heading_deg"]))
    rng = np.random.default_rng(startSeed)
    center_north, center_east = get_start_area_center(freeParams, ownRoute)
    for _ in range(1000):
        distance = freeParams["start_radius"]*np.sqrt(rng.uniform())
        direction = rng.uniform(0, 2*np.pi)
        north = center_north + distance*np.cos(direction)
        east = center_east + distance*np.sin(direction)
        if is_on_open_water(map_obj, north, east, freeParams["land_clearance"]) and is_far_from_own_ship(freeParams, ownRoute, north, east):
            return float(north), float(east), float(rng.uniform(-np.pi, np.pi))
    raise ValueError(f'No start found for start seed {startSeed} on open water and far enough from the own ship. '
                     f'Lower land_clearance or min_start_distance, or move the start area')


def get_route_bearing(route):  # Heading [rad] of the first route leg (0 = north, pi/2 = east)
    (north_0, east_0), (north_1, east_1) = route[0], route[1]
    return float(np.arctan2(east_1 - east_0, north_1 - north_0))


def laursen_to_world(laursenParams, ownRoute, north, east, heading):
    ''' Laursen's frame (EA-MAST): the own ship (his mA2) starts at (0, 0) and goes "north",
        heading 0 = "north", pi/2 = "east", in his metres. Here "north" is the direction of the
        own ship's first route leg and "east" is to its right, and lengths are multiplied by
        scale. Returns (north, east, yaw) in the map.
    '''
    bearing = get_route_bearing(ownRoute)
    scale = laursenParams["scale"]
    forward = np.array([np.cos(bearing), np.sin(bearing)])  # (north, east) of the own ship's direction
    right = np.array([-np.sin(bearing), np.cos(bearing)])
    position = ownRoute[0] + scale*(north*forward + east*right)
    return float(position[0]), float(position[1]), float(heading + bearing)


def get_laursen_start(laursenParams, map_obj, ownRoute):
    ''' The adversary's start (north, east, yaw) in the map, from laursen.start in Laursen's
        frame and units (see laursen_to_world). Raises ValueError if it is closer than
        min_start_distance (his units) to the own ship's start, or not on open water.
    '''
    start = laursenParams["start"]
    # The EA moves a too close start out to exactly min_start_distance, which rounding can make a hair less
    if np.hypot(start["north"], start["east"]) < laursenParams["min_start_distance"] - 1e-6:
        raise ValueError(f'The Laursen start ({start["north"]}, {start["east"]}) is closer than min_start_distance '
                         f'{laursenParams["min_start_distance"]} to the own ship')
    north, east, yaw = laursen_to_world(laursenParams, ownRoute, start["north"], start["east"], start["heading"])
    if not is_on_open_water(map_obj, north, east, laursenParams["land_clearance"]):
        raise ValueError(f'The Laursen start ({start["north"]}, {start["east"]}) is at ({north:.0f}, {east:.0f}) in the map, '
                         f'which is on land, outside the map or closer than land_clearance to land')
    return north, east, yaw


def get_dummy_route(north, east, yaw):  # Two waypoints, the second so far away that it is never reached
    farAway = 1e6
    return np.array([[north, east], [north + farAway*np.cos(yaw), east + farAway*np.sin(yaw)]])


def set_steady_engine(ship, speed):
    ''' Starts the engine as if the ship had been going straight at speed for a long time.
        MAR-AST starts the propeller at 0 rad/s and the throttle's integrators at its own values,
        so a ship starting at speed brakes for a few minutes until the engine catches up.
        Steady state in calm water: thrust equals the surge damping, the shaft torque from the
        throttle equals the propeller and friction torque, and both PI controllers have zero
        error, so their integrators alone give the shaft speed and throttle. The values are also
        written into MAR-AST's reset records, so every episode starts this way.
    '''
    machinery = ship.ship_machinery_model
    thrust = (ship.mass/ship.t_surge + ship.ku*speed)*speed
    omega = np.sqrt(thrust/(machinery.dp**4*machinery.kt))
    # Throttle (load) that holds omega: torque_me/r_me + torque_hsg/r_hsg = kp omega^2 + friction
    loadTorque = machinery.kp*omega**2 + machinery.d_me*omega/machinery.r_me + machinery.d_hsg*omega/machinery.r_hsg
    torquePerLoad = (machinery.mode.available_propulsion_power_main_engine/machinery.r_me
                     + machinery.mode.available_propulsion_power_electrical/machinery.r_hsg)/(omega + 0.1)
    throttle = loadTorque/torquePerLoad
    torqueCap = machinery.mode.available_propulsion_power_main_engine/5*np.pi/30  # MAR-AST's limit in main_engine_torque()
    if throttle > 1.1 or throttle*machinery.mode.available_propulsion_power_main_engine/(omega + 0.1) > torqueCap:
        raise ValueError(f'{ship.name_tag}: the engine cannot hold {speed} m/s steady (throttle {throttle:.2f})')
    machinery.omega = machinery._initial_parameters["omega"] = float(omega)
    machinery.d_omega = machinery._initial_parameters["d_omega"] = 0.0
    controller = ship.throttle_controller
    for pi, output in ((controller.ship_speed_controller, omega), (controller.shaft_speed_controller, throttle)):
        pi.error_i = pi._initial_state["error_i"] = float(output/pi.ki)


def build_swimmers(params):
    ''' Returns the swimmers described by params["swimmers"], as a list of MovingObjectModel
        (empty if count is 0 or the block is missing). Swimmer i gets seed first_seed + i, so
        every swimmer has its own path, and the same seeds always give the same paths. Each
        starts within start_radius m of the point route_fraction along the own ship's route.
    '''
    swimmerParams = params.get("swimmers")
    if swimmerParams is None or swimmerParams["count"] == 0:
        return []
    ownRoute = load_route(params["own_route"])
    center_north, center_east = get_point_along_route(ownRoute, swimmerParams["route_fraction"])
    return [MovingObjectModel(
                center_north=center_north,
                center_east=center_east,
                start_radius=swimmerParams["start_radius"],
                speed=swimmerParams["speed"],
                heading_change_sigma=np.deg2rad(swimmerParams["heading_change_sigma_deg"]),
                time_step=params["time_step"],
                max_sim_time=params["max_sim_time"],
                seed=swimmerParams["first_seed"] + i,
                name_tag=f'Swimmer {i + 1}',  # MAR-AST tells assets apart by name, so the names must differ
                length=swimmerParams["length"],
                width=swimmerParams["width"])
            for i in range(swimmerParams["count"])]


def build_two_ship_env(params):
    ''' Returns (env, assets, map_gdfs). assets[0] is the own ship (system under test,
        SBMPC collision avoidance), assets[1] is the adversary (AdversaryShipModel).
        assets[2:] are the swimmers from params["swimmers"] (MovingObjectModel). The own
        ship's SBMPC avoids them, and MAR-AST's collision check stops a ship that hits one.
    '''
    time_step = params["time_step"]
    args = SimpleNamespace(time_step=time_step, ship_draw=False, time_since_last_ship_drawing=30)

    # np.random is used for the wave phases when a ship is created
    np.random.seed(params["env_seed"])

    map_gdfs = get_gdf_from_gpkg(get_map_file(params["map"]),
                                 "frame_3857", "ocean_3857", "land_3857", "coast_3857", "water_3857")
    frame_gdf, land_gdf = map_gdfs[0], map_gdfs[2]
    map = [PolygonObstacle(get_polygon_from_gdf(land_gdf)), frame_gdf]

    ship_config = ShipConfiguration(
        coefficient_of_deadweight_to_displacement=0.7,
        bunkers=200000,
        ballast=200000,
        length_of_ship=80,
        width_of_ship=16,
        added_mass_coefficient_in_surge=0.4,
        added_mass_coefficient_in_sway=0.4,
        added_mass_coefficient_in_yaw=0.4,
        dead_weight_tonnage=3850000,
        mass_over_linear_friction_coefficient_in_surge=130,
        mass_over_linear_friction_coefficient_in_sway=18,
        mass_over_linear_friction_coefficient_in_yaw=90,
        nonlinear_friction_coefficient__in_surge=2400,
        nonlinear_friction_coefficient__in_sway=4000,
        nonlinear_friction_coefficient__in_yaw=400
    )
    wave_model_config = WaveModelConfiguration(
        minimum_wave_frequency=0.4,
        maximum_wave_frequency=2.5,
        wave_frequency_discrete_unit_count=50,
        minimum_spreading_angle=-np.pi,
        maximum_spreading_angle=np.pi,
        spreading_angle_discrete_unit_count=10,
        spreading_coefficient=1,
        rho=1025.0,
        timestep_size=time_step
    )
    current_model_config = CurrentModelConfiguration(
        initial_current_velocity=0.01,
        current_velocity_standard_deviation=0.0075,
        current_velocity_decay_rate=0.025,
        initial_current_direction=np.deg2rad(0.0),
        current_direction_standard_deviation=0.025,
        current_direction_decay_rate=0.025,
        timestep_size=time_step
    )
    wind_model_config = WindModelConfiguration(
        initial_mean_wind_velocity=None,
        mean_wind_velocity_decay_rate=0.025,
        mean_wind_velocity_standard_deviation=0.005,
        initial_wind_direction=np.deg2rad(0.0),
        wind_direction_decay_rate=0.025,
        wind_direction_standard_deviation=0.025,
        minimum_mean_wind_velocity=0.0,
        maximum_mean_wind_velocity=42.0,
        minimum_wind_gust_frequency=0.06,
        maximum_wind_gust_frequency=0.4,
        wind_gust_frequency_discrete_unit_count=100,
        clip_speed_nonnegative=True,
        kappa_parameter=0.0026,
        U10=10.0,
        wind_evaluation_height=5.0,
        timestep_size=time_step
    )

    main_engine_capacity = 2160e3
    diesel_gen_capacity = 510e3
    pto_mode = MachineryMode(params=MachineryModeParams(
        main_engine_capacity=main_engine_capacity, electrical_capacity=0,
        shaft_generator_state='GEN', name_tag='PTO'))
    mec_mode = MachineryMode(params=MachineryModeParams(
        main_engine_capacity=main_engine_capacity, electrical_capacity=diesel_gen_capacity,
        shaft_generator_state='OFF', name_tag='MEC'))
    pti_mode = MachineryMode(params=MachineryModeParams(
        main_engine_capacity=0, electrical_capacity=2*diesel_gen_capacity,
        shaft_generator_state='MOTOR', name_tag='PTI'))
    machinery_config = MachinerySystemConfiguration(
        machinery_modes=MachineryModes([pto_mode, mec_mode, pti_mode]),
        machinery_operating_mode=1,
        linear_friction_main_engine=68,
        linear_friction_hybrid_shaft_generator=57,
        gear_ratio_between_main_engine_and_propeller=0.6,
        gear_ratio_between_hybrid_shaft_generator_and_propeller=0.6,
        propeller_inertia=6000,
        propeller_diameter=3.1,
        propeller_speed_to_torque_coefficient=7.5,
        propeller_speed_to_thrust_force_coefficient=1.7,
        hotel_load=200000,
        rated_speed_main_engine_rpm=1000,
        rudder_angle_to_sway_force_coefficient=50e3,
        rudder_angle_to_yaw_force_coefficient=500e3,
        max_rudder_angle_degrees=35,
        max_rudder_rate_degree_per_s=2.3,
        specific_fuel_consumption_coefficients_me=SpecificFuelConsumptionWartila6L26().fuel_consumption_coefficients(),
        specific_fuel_consumption_coefficients_dg=SpecificFuelConsumptionBaudouin6M26Dot3().fuel_consumption_coefficients()
    )

    def build_asset(shipClass, name_tag, route, heading_gains, colav_mode):  # route: array of waypoints, columns north, east
        (north_0, east_0), (north_1, east_1) = route[0], route[1]
        simulation_config = SimulationConfiguration(
            initial_north_position_m=north_0,
            initial_east_position_m=east_0,
            initial_yaw_angle_rad=np.arctan2(east_1 - east_0, north_1 - north_0),  # Along the first route leg
            initial_forward_speed_m_per_s=params["initial_forward_speed"],
            initial_sideways_speed_m_per_s=0.0,
            initial_yaw_rate_rad_per_s=0.0,
            integration_step=time_step,
            simulation_time=params["max_sim_time"],
        )
        ship = shipClass(
            ship_config=ship_config,
            simulation_config=simulation_config,
            wave_model_config=wave_model_config,
            current_model_config=current_model_config,
            wind_model_config=wind_model_config,
            machinery_config=machinery_config,
            throttle_controller_gain=ThrottleControllerGains(
                kp_ship_speed=2.50, ki_ship_speed=0.025, kp_shaft_speed=0.05, ki_shaft_speed=0.0001),
            heading_controller_gain=HeadingControllerGains(**heading_gains),
            los_parameters=LosParameters(
                radius_of_acceptance=300, lookahead_distance=1000, integral_gain=0.002, integrator_windup_limit=4000),
            name_tag=name_tag,
            route_name=route,
            engine_steps_per_time_step=params["engine_step_count"],
            initial_propeller_shaft_speed_rad_per_s=0,
            initial_propeller_shaft_acc_rad_per_sec2=0,
            desired_speed=params["desired_speed"],
            cross_track_error_tolerance=750,
            nav_fail_time=300,
            map_obj=map[0],
            colav_mode=colav_mode,
            print_status=False
        )
        if params.get("initial_engine", "stopped") == "steady":  # "stopped": MAR-AST's start, see set_steady_engine
            set_steady_engine(ship, params["initial_forward_speed"])
        return wrap_asset(ship)

    def wrap_asset(model):
        info = AssetInfo(
            current_north=model.north,
            current_east=model.east,
            current_yaw_angle=model.yaw_angle,
            forward_speed=model.forward_speed,
            sideways_speed=model.sideways_speed,
            name_tag=model.name_tag,
            ship_length=model.l_ship,
            ship_width=model.w_ship
        )
        return ShipAsset(ship_model=model, info=info)

    ownRoute = load_route(params["own_route"])
    adversaryMode = params.get("adversary_mode", "route")
    if adversaryMode == "free":  # No route: random or fixed start, steered directly by the solver
        freeParams = params["free_adversary"]
        start = sample_free_start(freeParams, freeParams["start_seed"], map[0], ownRoute)
        adversaryRoute = get_dummy_route(*start)
    elif adversaryMode == "laursen":  # No route either: start from params["laursen"], steered by sampled speed and heading
        start = get_laursen_start(params["laursen"], map[0], ownRoute)
        adversaryRoute = get_dummy_route(*start)
    else:
        adversaryRoute = load_route(params["adversary_route"])
    ownColav = {"sbmpc": "sbmpc", "none": None}[params.get("own_colav", "sbmpc")]  # "none": the own ship never evades
    assets = [
        build_asset(ShipModel, 'Own ship', ownRoute, params["own_heading_gains"], ownColav),
        # The adversary needs 'sbmpc' for the hook that injects the solver's heading offset, see adversaryShip.py
        build_asset(AdversaryShipModel, 'Adversary ship', adversaryRoute, params["adversary_heading_gains"], 'sbmpc'),
    ]
    if adversaryMode in ("free", "laursen"):
        assets[1].ship_model.steer_freely()
    assets += [wrap_asset(swimmer) for swimmer in build_swimmers(params)]
    env = MultiShipEnv(
        assets=assets,
        map=map,
        wave_model_config=wave_model_config,
        current_model_config=current_model_config,
        wind_model_config=wind_model_config,
        args=args,
        include_wave=params["include_wave"],
        include_wind=params["include_wind"],
        include_current=params["include_current"],
        seed=params["env_seed"])
    return env, assets, map_gdfs
