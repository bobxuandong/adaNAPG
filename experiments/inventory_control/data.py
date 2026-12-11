"""Download and prepare the inventory bill of materials."""

import pickle

from ..common import input_file, save_arrays


BOM_URL = "https://raw.githubusercontent.com/wangruohai/LSIO-RNNISA/main/data/test_bom_1000.pkl"
BOM_SHA256 = "805dba7830bda40b260800c3a648f00a07d71c4a7bfeab0a2e95c415a046aa1f"


def prepare(directory, raw_dir):
    path = directory / "bom_1000.npz"
    if path.exists():
        return path
    source = input_file(BOM_URL, BOM_SHA256, directory, raw_dir)
    # Load only the hash-verified instance, then cache it as numeric arrays.
    import networkx as nx

    graph = pickle.loads(source.read_bytes())
    nodes = list(graph.nodes)
    position = {node: i for i, node in enumerate(nodes)}
    row, col, weight = zip(*((position[parent], position[part], attrs["weight"])
                             for parent, part, attrs in graph.edges(data=True)))
    external = [node for node in nodes if graph.in_degree(node) == 0]
    if (len(nodes), len(external)) != (1000, 20):
        raise ValueError("Unexpected supply network dimensions")
    save_arrays(
        path, row=row, col=col, weight=weight,
        hold=[graph.nodes[node]["holdcost"] for node in nodes],
        lead=[graph.nodes[node]["leadtime"] for node in nodes],
        demand_nodes=[position[node] for node in external],
        demand_mean=[graph.nodes[node]["mean"] for node in external],
        demand_std=[graph.nodes[node]["std"] for node in external],
        stages=nx.dag_longest_path_length(graph) + 1,
    )
    return path
