"""Extract the radial bus tree of a solved OpenDSS feeder.

This is where the feeder becomes a graph: buses are nodes and series
components (lines, switches, transformers, voltage regulators) are edges.
Distribution feeders are operated radially, so the result must be a tree
rooted at the substation source bus; anything else (meshes, open phases,
unsupported series elements) raises rather than being silently approximated.
The output dict is saved as ``graph.json`` and converted to tensors by
``export.export_graph``.
"""
from __future__ import annotations

from collections import defaultdict

import networkx as nx
import numpy as np

from .simulator import bus_name, names

# DSS LineUnits: none, mi, kft, km, m, ft, in, cm, mm.
METERS = {1: 1609.344, 2: 304.8, 3: 1000.0, 4: 1.0,
          5: 0.3048, 6: 0.0254, 7: 0.01, 8: 0.001}


def source_component(dss):
    """Find the buses electrically connected to the single voltage source.

    Open/disabled tie stubs are dropped only when they contain no enabled load
    or PV, so no customer silently disappears from the graph.

    Returns:
        ``(active_buses, inactive_buses)`` as sets of bus names.
    """
    sources = names(dss.Vsources)
    if len(sources) != 1:
        raise ValueError("Pilot requires one voltage source")
    dss.Vsources.Name(sources[0])
    root = bus_name(dss.CktElement.BusNames()[0])
    graph = nx.Graph()
    graph.add_nodes_from(dss.Circuit.AllBusNames())
    for interface in (dss.Lines, dss.Transformers):
        for name in names(interface):
            interface.Name(name)
            if not dss.CktElement.Enabled():
                continue
            if any(all(dss.CktElement.IsOpen(terminal, conductor)
                       for conductor in range(1, dss.CktElement.NumConductors() + 1))
                   for terminal in range(1, dss.CktElement.NumTerminals() + 1)):
                continue
            buses = list(dict.fromkeys(bus_name(value) for value in dss.CktElement.BusNames()))
            for bus in buses[1:]:
                graph.add_edge(buses[0], bus)
    active = set(nx.node_connected_component(graph, root))
    for interface, kind in ((dss.Loads, "load"), (dss.PVsystems, "PV")):
        for name in names(interface):
            interface.Name(name)
            if dss.CktElement.Enabled() and bus_name(dss.CktElement.BusNames()[0]) not in active:
                raise ValueError(f"Enabled {kind} {name} lies outside the source-connected component")
    return active, set(graph) - active


def orient_tree(nodes, edges, root):
    """Orient an undirected edge list into a rooted tree by BFS from ``root``.

    Does not silently replace a meshed or disconnected circuit with a tree:
    raises ValueError unless the multigraph is exactly one tree.

    Returns:
        ``(order, parents, depths, oriented_edges)``: BFS (root-first) bus
        order, ``{bus: parent or None}``, ``{bus: hop depth}``, and the edges
        with ``parent``/``child`` keys added.
    """
    graph = nx.MultiGraph()
    graph.add_nodes_from(nodes)
    for index, edge in enumerate(edges):
        graph.add_edge(edge["a"], edge["b"], key=index)
    if root not in graph or not nx.is_tree(graph):
        raise ValueError(f"Expected one radial connected feeder: nodes={len(graph)}, "
                         f"edges={graph.number_of_edges()}, components={nx.number_connected_components(graph)}")
    order = list(nx.bfs_tree(graph, root))
    parents = {root: None}
    depths = {root: 0}
    oriented = []
    for parent, child in nx.bfs_edges(graph, root):
        index = next(iter(graph[parent][child]))
        parents[child] = parent
        depths[child] = depths[parent] + 1
        oriented.append({**edges[index], "parent": parent, "child": child})
    return order, parents, depths, oriented


def extract_graph(simulator, snapshot):
    """Build the feeder graph dict from a simulator with ``snapshot`` applied.

    Args:
        simulator: ``simulator.Simulator`` after ``apply_snapshot`` (bus
            voltages are read from its last solve).
        snapshot: snapshot dict with per-load and per-PV kW/kvar.

    Returns:
        Dict with ``root``, ``nodes`` (BFS order; per-bus load kW/kvar,
        existing PV kW/kvar, kV base line-to-neutral, phases, baseline min/max
        voltage in pu, role flags, parent, depth), ``edges`` (component
        type, length in m, R/X matrices in ohms, ratings, transformer windings,
        terminal wiring), ``shunts`` (capacitors etc., recorded but not edges)
        and a ``topology`` summary.
    """
    dss = simulator.dss
    loads = defaultdict(list)
    for load in snapshot["loads"]:
        loads[bus_name(load["connection"])].append(load)
    pvs = defaultdict(list)
    for pv in snapshot.get("pvs", []):
        pvs[bus_name(pv["connection"])].append(pv)
    sources = names(dss.Vsources)
    if len(sources) != 1:
        raise ValueError("Pilot requires one voltage source")
    dss.Vsources.Name(sources[0])
    root = bus_name(dss.CktElement.BusNames()[0])
    nodes = {}
    for name in dss.Circuit.AllBusNames():
        if name not in simulator.energized_buses:
            continue
        dss.Circuit.SetActiveBus(name)
        phases = [int(p) for p in dss.Bus.Nodes() if p != 0]
        voltages = [float(v) for p, v in zip(dss.Bus.Nodes(), dss.Bus.puVmagAngle()[::2]) if p != 0]
        if any(phase not in (1, 2, 3) for phase in phases):
            raise ValueError(f"Unsupported phase identifier at {name}")
        nodes[name] = {"name": name, "kv_base_ln": dss.Bus.kVBase(), "phases": phases,
                       "load_kw": sum(load["kw"] for load in loads[name]),
                       "load_kvar": sum(load["kvar"] for load in loads[name]),
                       "existing_pv_kw": sum(pv["kw"] for pv in pvs[name]),
                       "existing_pv_kvar": sum(pv["kvar"] for pv in pvs[name]),
                       "pv_connections": pvs[name],
                       "voltage_min_pu": min(voltages), "voltage_max_pu": max(voltages),
                       "is_load": bool(loads[name]), "is_root": name == root,
                       "is_transformer_terminal": False, "is_regulator_terminal": False,
                       "load_connections": loads[name]}
    regulator_transformers = set()
    for name in names(dss.RegControls):
        dss.RegControls.Name(name)
        regulator_transformers.add(dss.RegControls.Transformer().lower())
    edges = []
    for name in names(dss.Lines):
        dss.Lines.Name(name)
        if not dss.CktElement.Enabled():
            continue
        connections = dss.CktElement.BusNames()
        if not any(bus_name(value) in nodes for value in connections):
            continue
        if any(all(dss.CktElement.IsOpen(t, c) for c in range(1, dss.CktElement.NumConductors() + 1)) for t in (1, 2)):
            continue
        if any(dss.CktElement.IsOpen(t, c) for t in (1, 2)
               for c in range(1, dss.CktElement.NumConductors() + 1)):
            # An explicit failure avoids silently dropping partially open phase paths.
            raise ValueError(f"Open/partially open line needs phase-aware extraction: {name}")
        connections = dss.CktElement.BusNames()
        nc = dss.CktElement.NumConductors()
        terminal_nodes = np.asarray(dss.CktElement.NodeOrder()).reshape(-1, nc).tolist()
        unit = dss.Lines.Units()
        is_switch = dss.Lines.IsSwitch()
        if unit not in METERS and not is_switch:
            raise ValueError(f"Line {name} lacks physical length units")
        length = dss.Lines.Length()
        # RMatrix/XMatrix are ohms per unit length; scale by length to get total ohms.
        r = np.asarray(dss.Lines.RMatrix()).reshape(dss.Lines.Phases(), -1) * length
        x = np.asarray(dss.Lines.XMatrix()).reshape(dss.Lines.Phases(), -1) * length
        edges.append({"name": "Line." + name, "a": bus_name(connections[0]), "b": bus_name(connections[1]),
                      "kind": "switch" if is_switch else "line",
                      "connections": connections, "terminal_nodes": terminal_nodes,
                      "length_m": 0.0 if is_switch else length * METERS[unit],
                      "r_matrix_ohm": r.tolist(), "x_matrix_ohm": x.tolist(),
                      "r_self_mean_ohm": float(np.diag(r).mean()), "x_self_mean_ohm": float(np.diag(x).mean()),
                      "normal_amps": dss.CktElement.NormalAmps(), "windings": []})
    for name in names(dss.Transformers):
        dss.Transformers.Name(name)
        if not dss.CktElement.Enabled():
            continue
        connections = dss.CktElement.BusNames()
        if not any(bus_name(value) in nodes for value in connections):
            continue
        nc = dss.CktElement.NumConductors()
        terminal_nodes = np.asarray(dss.CktElement.NodeOrder()).reshape(-1, nc).tolist()
        endpoints = list(dict.fromkeys(bus_name(value) for value in connections))
        if len(endpoints) != 2:
            raise ValueError(f"Transformer {name} has {len(endpoints)} distinct bus terminals; needs auxiliary component node")
        windings = []
        for winding, connection in enumerate(connections, 1):
            dss.Transformers.Wdg(winding)
            windings.append({"connection": connection, "kv": dss.Transformers.kV(),
                             "kva": dss.Transformers.kVA(), "r_percent": dss.Transformers.R(),
                             "tap": dss.Transformers.Tap(), "delta": dss.Transformers.IsDelta()})
        normal_kva = float(dss.Properties.Value("normhkva"))
        kind = "regulator" if name.lower() in regulator_transformers else "transformer"
        for endpoint in endpoints:
            nodes[endpoint]["is_transformer_terminal"] = True
            nodes[endpoint]["is_regulator_terminal"] |= kind == "regulator"
        edges.append({"name": "Transformer." + name, "a": endpoints[0], "b": endpoints[1], "kind": kind,
                      "connections": connections, "terminal_nodes": terminal_nodes, "windings": windings,
                      "normal_kva": normal_kva, "xhl_percent": dss.Transformers.Xhl(),
                      "xht_percent": dss.Transformers.Xht(), "xlt_percent": dss.Transformers.Xlt(),
                      "length_m": 0.0, "normal_amps": 0.0,
                      "r_self_mean_ohm": 0.0, "x_self_mean_ohm": 0.0})
    # Walk every power-delivery element: shunts (e.g. capacitors) are recorded,
    # any other energized series element we did not model above is an error.
    supported = {edge["name"].lower() for edge in edges}
    shunts = []
    i = dss.PDElements.First()
    while i:
        name = dss.CktElement.Name()
        touches_source = any(bus_name(value) in nodes for value in dss.CktElement.BusNames())
        fully_open = any(all(dss.CktElement.IsOpen(t, c) for c in range(1, dss.CktElement.NumConductors() + 1))
                         for t in range(1, dss.CktElement.NumTerminals() + 1))
        if not touches_source or fully_open:
            i = dss.PDElements.Next()
            continue
        if dss.CktElement.Enabled() and dss.PDElements.IsShunt():
            powers = dss.CktElement.Powers()
            shunts.append({"name": name, "connections": dss.CktElement.BusNames(),
                           "injection_kw": -sum(powers[::2]), "injection_kvar": -sum(powers[1::2])})
        elif dss.CktElement.Enabled() and dss.CktElement.NumTerminals() > 1 and name.lower() not in supported:
            raise ValueError(f"Unrepresented series component: {name}")
        i = dss.PDElements.Next()
    order, parents, depths, edges = orient_tree(nodes, edges, root)
    for name in nodes:
        nodes[name].update(parent=parents[name], depth=depths[name])
    return {"feeder_id": simulator.config["feeder_id"],
            "source_master_key": simulator.config.get("master_key"),
            "profile_index": snapshot.get("profile_index"), "root": root,
            "nodes": [nodes[name] for name in order], "edges": edges, "shunts": shunts,
            "topology": {"is_tree": True, "node_count": len(nodes), "edge_count": len(edges),
                         "max_depth": max(depths.values()), "inactive_bus_count": len(simulator.inactive_buses)},
            "inactive_buses": sorted(simulator.inactive_buses)}
