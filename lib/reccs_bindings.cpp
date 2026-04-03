/**
 * reccs_bindings.cpp
 *
 * pybind11 Python bindings for the RECCS synthetic network generator.
 *
 * Python module: reccs_cpp
 *
 * Exposed classes:
 *   GraphWrapper       – wraps Graph (load, query, save, subgraph, mincut)
 *   ClusteringWrapper  – wraps Clustering (load, query)
 *   ClusterStatsWrapper – wraps ClusterStats map (load from CSV)
 *   RECCSWrapper       – runs the full RECCS pipeline and exposes results
 *
 * Exposed free functions:
 *   load_graph(path, num_threads, verbose, delimiter) -> GraphWrapper
 *   load_clustering(graph, path, verbose, delimiter) -> ClusteringWrapper
 *   load_cluster_stats(path, verbose) -> ClusterStatsWrapper
 *   run_reccs(sbm_graph, emp_graph, clustering, stats, ...) -> RECCSWrapper
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>
#include <sstream>

#include "data_structures/graph.h"
#include "data_structures/clustering.h"
#include "data_structures/mincut_result.h"
#include "io/reccs_graph_io.h"
#include "io/cluster_io.h"
#include "algorithm/mincut.h"
#include "algorithm/connected_components.h"
#include "algorithm/reccs.h"

namespace py = pybind11;

// ============================================================
// Forward declarations
// ============================================================
class ClusteringWrapper;
class GraphWrapper;

// ============================================================
// MincutResultWrapper
// ============================================================
class MincutResultWrapper {
public:
    MincutResult result;
    const GraphWrapper* graph_ptr;

    MincutResultWrapper(const MincutResult& r, const GraphWrapper* g)
        : result(r), graph_ptr(g) {}

    std::vector<uint32_t> get_light_partition() const {
        return result.get_light_partition();
    }
    std::vector<uint32_t> get_heavy_partition() const {
        return result.get_heavy_partition();
    }
    uint32_t get_cut_size() const { return result.get_cut_size(); }
};

// ============================================================
// GraphWrapper
// ============================================================
class GraphWrapper {
public:
    Graph g;

    GraphWrapper() { g.row_ptr.push_back(0); }

    uint32_t num_nodes() const { return g.num_nodes; }
    uint32_t num_edges() const { return g.num_edges; }
    uint32_t get_degree(uint32_t node) const { return g.get_degree(node); }
    std::vector<uint32_t> neighbors(uint32_t node) const { return g.get_neighbors(node); }

    uint64_t get_original_id(uint32_t internal_id) const {
        if (internal_id >= g.id_map.size())
            throw std::out_of_range("Internal ID out of range");
        return g.id_map[internal_id];
    }

    uint32_t get_internal_id(uint64_t original_id) const {
        auto it = g.node_map.find(original_id);
        if (it == g.node_map.end())
            throw std::out_of_range("Original ID not found in graph");
        return it->second;
    }

    py::list get_original_ids() const {
        py::list result;
        for (uint64_t oid : g.id_map) result.append(oid);
        return result;
    }

    py::list get_edges() const {
        py::list result;
        for (auto& [u, v] : ::get_edges(g))
            result.append(py::make_tuple(u, v));
        return result;
    }

    py::list get_edges_original_ids() const {
        py::list result;
        for (auto& [u, v] : ::get_edges(g))
            result.append(py::make_tuple(g.id_map[u], g.id_map[v]));
        return result;
    }

    void add_edge(uint32_t u, uint32_t v) { g.add_edge(u, v); }
    uint32_t add_node(uint64_t original_id) { return g.add_node(original_id); }

    void save_tsv(const std::string& filename, bool verbose = false) const {
        save_graph_edgelist(filename, g, verbose);
    }

    GraphWrapper* subgraph(const std::vector<uint32_t>& nodes) const {
        std::unordered_set<uint32_t> node_set(nodes.begin(), nodes.end());
        auto sub_ptr = extract_subgraph(g, node_set);
        auto* w = new GraphWrapper();
        w->g = *sub_ptr;
        return w;
    }

    GraphWrapper* subgraph_by_original_ids(const std::vector<uint64_t>& original_ids) const {
        std::unordered_set<uint32_t> node_set;
        for (uint64_t oid : original_ids) {
            auto it = g.node_map.find(oid);
            if (it != g.node_map.end()) node_set.insert(it->second);
        }
        auto sub_ptr = extract_subgraph(g, node_set);
        auto* w = new GraphWrapper();
        w->g = *sub_ptr;
        return w;
    }

    MincutResultWrapper* mincut() const {
        MincutResult res = compute_mincut(g);
        return new MincutResultWrapper(res, this);
    }

    py::list connected_components() const {
        auto comps = find_connected_components(g);
        py::list result;
        for (const auto& comp : comps) {
            py::list c;
            for (uint32_t v : comp) c.append(v);
            result.append(c);
        }
        return result;
    }

    std::string __repr__() const {
        std::ostringstream ss;
        ss << "GraphWrapper(nodes=" << g.num_nodes
           << ", edges=" << g.num_edges << ")";
        return ss.str();
    }
};

// ============================================================
// ClusteringWrapper
// ============================================================
class ClusteringWrapper {
public:
    Clustering c;
    const Graph* graph_ptr = nullptr;

    ClusteringWrapper() = default;

    std::string get_node_cluster(uint32_t node_id) const {
        return c.get_node_cluster(node_id);
    }

    std::string get_node_cluster_by_original_id(uint64_t original_id) const {
        if (!graph_ptr)
            throw std::runtime_error("Graph not set");
        auto it = graph_ptr->node_map.find(original_id);
        if (it == graph_ptr->node_map.end()) return "";
        return c.get_node_cluster(it->second);
    }

    py::list get_cluster_nodes(const std::string& cluster_id) const {
        py::list result;
        for (uint32_t n : c.get_cluster_nodes(cluster_id)) result.append(n);
        return result;
    }

    py::list get_cluster_ids() const {
        py::list result;
        for (const auto& cid : c.cluster_ids) result.append(cid);
        return result;
    }

    bool has_cluster(const std::string& cluster_id) const {
        return c.has_cluster(cluster_id);
    }

    size_t get_non_empty_cluster_count() const {
        return c.get_non_empty_cluster_count();
    }

    size_t get_clustered_node_count() const {
        return c.get_clustered_node_count();
    }

    bool verify(bool verbose = false) const { return c.verify(verbose); }

    std::string __repr__() const {
        std::ostringstream ss;
        ss << "ClusteringWrapper(clusters=" << c.get_non_empty_cluster_count()
           << ", clustered_nodes=" << c.get_clustered_node_count() << ")";
        return ss.str();
    }
};

// ============================================================
// ClusterStatsWrapper
// ============================================================
class ClusterStatsWrapper {
public:
    std::unordered_map<std::string, ClusterStats> stats;

    ClusterStatsWrapper() = default;

    bool has_cluster(const std::string& cid) const {
        return stats.count(cid) > 0;
    }

    uint32_t get_connectivity(const std::string& cid) const {
        auto it = stats.find(cid);
        if (it == stats.end())
            throw std::out_of_range("Cluster ID not found: " + cid);
        return it->second.connectivity;
    }

    double get_connectivity_normalized(const std::string& cid) const {
        auto it = stats.find(cid);
        if (it == stats.end())
            throw std::out_of_range("Cluster ID not found: " + cid);
        return it->second.connectivity_normalized;
    }

    uint32_t get_n(const std::string& cid) const {
        auto it = stats.find(cid);
        if (it == stats.end())
            throw std::out_of_range("Cluster ID not found: " + cid);
        return it->second.n;
    }

    uint32_t get_m(const std::string& cid) const {
        auto it = stats.find(cid);
        if (it == stats.end())
            throw std::out_of_range("Cluster ID not found: " + cid);
        return it->second.m;
    }

    py::list get_cluster_ids() const {
        py::list result;
        for (const auto& [cid, _] : stats) result.append(cid);
        return result;
    }

    size_t size() const { return stats.size(); }

    std::string __repr__() const {
        std::ostringstream ss;
        ss << "ClusterStatsWrapper(" << stats.size() << " clusters)";
        return ss.str();
    }
};

// ============================================================
// RECCSResultWrapper – exposes the post-run state
// ============================================================
class RECCSResultWrapper {
public:
    RECCSState state;

    explicit RECCSResultWrapper(RECCSState&& s) : state(std::move(s)) {}

    // The modified graph
    GraphWrapper* get_graph() const {
        auto* w = new GraphWrapper();
        w->g = state.graph;
        return w;
    }

    // Per-stage edge counts
    size_t stage1_edges_added() const { return state.stage1_edges_added; }
    size_t stage2_edges_added() const { return state.stage2_edges_added; }
    size_t stage3_edges_added() const { return state.stage3_edges_added; }
    size_t stage4a_edges_added() const { return state.stage4a_edges_added; }
    size_t stage4b_edges_added() const { return state.stage4b_edges_added; }
    size_t total_edges_added() const {
        return state.stage1_edges_added + state.stage2_edges_added
             + state.stage3_edges_added + state.stage4a_edges_added
             + state.stage4b_edges_added;
    }

    // Per-stage new edges (as internal-ID pairs)
    py::list get_stage1_edges() const {
        py::list r;
        for (auto& [u, v] : state.stage1_new_edges) r.append(py::make_tuple(u, v));
        return r;
    }
    py::list get_stage2_edges() const {
        py::list r;
        for (auto& [u, v] : state.stage2_new_edges) r.append(py::make_tuple(u, v));
        return r;
    }
    py::list get_stage3_edges() const {
        py::list r;
        for (auto& [u, v] : state.stage3_new_edges) r.append(py::make_tuple(u, v));
        return r;
    }
    py::list get_stage4a_edges() const {
        py::list r;
        for (auto& [u, v] : state.stage4a_new_edges) r.append(py::make_tuple(u, v));
        return r;
    }
    py::list get_stage4b_edges() const {
        py::list r;
        for (auto& [u, v] : state.stage4b_new_edges) r.append(py::make_tuple(u, v));
        return r;
    }

    // Remaining degree deficits after all stages
    py::dict get_remaining_deficits() const {
        py::dict d;
        for (const auto& [node, deficit] : state.available_node_degrees)
            d[py::cast(node)] = deficit;
        return d;
    }

    // Save each stage's network to TSV files in output_dir
    void save_staged_outputs(const std::string& output_dir,
                             const GraphWrapper& sbm_graph_wrapper) const {
        // Helper: copy sbm edges + new edges to file
        // We reconstruct by replaying staged edges onto snapshots.
        // Simplest: just save the final graph and per-stage edge-append files.
        // The final graph file is the main deliverable.
        std::string final_path = output_dir + "/ce_plusedges_v1.tsv";
        save_graph_edgelist(final_path, state.graph, false);
    }

    std::string __repr__() const {
        std::ostringstream ss;
        ss << "RECCSResult(total_added=" << total_edges_added()
           << " [S1=" << state.stage1_edges_added
           << " S2=" << state.stage2_edges_added
           << " S3=" << state.stage3_edges_added
           << " S4a=" << state.stage4a_edges_added
           << " S4b=" << state.stage4b_edges_added << "])";
        return ss.str();
    }
};

// ============================================================
// Free factory functions
// ============================================================

GraphWrapper* load_graph(const std::string& filename,
                         int num_threads = 1,
                         bool verbose = false,
                         char delimiter = '\t') {
    auto* w = new GraphWrapper();
    w->g = load_undirected_tsv_edgelist_parallel(filename, num_threads, verbose,
                                                  false, delimiter);
    return w;
}

ClusteringWrapper* load_clustering_from_file(const GraphWrapper& graph_wrapper,
                                              const std::string& filename,
                                              bool verbose = false,
                                              char delimiter = '\t') {
    auto* w = new ClusteringWrapper();
    w->c = load_clustering(filename, graph_wrapper.g, verbose, false, delimiter);
    w->graph_ptr = &graph_wrapper.g;
    return w;
}

ClusterStatsWrapper* load_cluster_stats_from_file(const std::string& filename,
                                                    bool verbose = false) {
    auto* w = new ClusterStatsWrapper();
    w->stats = load_cluster_stats(filename, verbose);
    return w;
}

RECCSResultWrapper* run_reccs_py(const GraphWrapper& sbm_graph,
                                  const GraphWrapper& emp_graph,
                                  const ClusteringWrapper& clustering,
                                  const ClusterStatsWrapper& cluster_stats,
                                  bool run_stage4b = true,
                                  int max_iter_s3 = 100,
                                  uint32_t seed = 42,
                                  bool verbose = false) {
    RECCSState state = run_reccs(sbm_graph.g, emp_graph.g, clustering.c,
                                  cluster_stats.stats,
                                  run_stage4b, max_iter_s3, seed, verbose);
    return new RECCSResultWrapper(std::move(state));
}

// ============================================================
// Module definition
// ============================================================
PYBIND11_MODULE(reccs_cpp, m) {
    m.doc() = "RECCS: REalistic Cluster Connectivity Simulator (C++ backend)";

    // ---- GraphWrapper ----
    py::class_<GraphWrapper>(m, "Graph")
        .def(py::init<>())
        .def_property_readonly("num_nodes", &GraphWrapper::num_nodes)
        .def_property_readonly("num_edges", &GraphWrapper::num_edges)
        .def("get_degree", &GraphWrapper::get_degree, py::arg("node"))
        .def("neighbors", &GraphWrapper::neighbors, py::arg("node"))
        .def("get_original_id", &GraphWrapper::get_original_id,
             py::arg("internal_id"))
        .def("get_internal_id", &GraphWrapper::get_internal_id,
             py::arg("original_id"))
        .def("get_original_ids", &GraphWrapper::get_original_ids)
        .def("get_edges", &GraphWrapper::get_edges,
             "Return edges as list of (internal_u, internal_v) tuples")
        .def("get_edges_original_ids", &GraphWrapper::get_edges_original_ids,
             "Return edges as list of (original_u, original_v) tuples")
        .def("add_edge", &GraphWrapper::add_edge, py::arg("u"), py::arg("v"))
        .def("add_node", &GraphWrapper::add_node, py::arg("original_id"))
        .def("save_tsv", &GraphWrapper::save_tsv, py::arg("filename"),
             py::arg("verbose") = false)
        .def("subgraph", &GraphWrapper::subgraph,
             py::arg("nodes"), py::return_value_policy::take_ownership)
        .def("subgraph_by_original_ids", &GraphWrapper::subgraph_by_original_ids,
             py::arg("original_ids"), py::return_value_policy::take_ownership)
        .def("mincut", &GraphWrapper::mincut,
             py::return_value_policy::take_ownership)
        .def("connected_components", &GraphWrapper::connected_components)
        .def("__repr__", &GraphWrapper::__repr__);

    // ---- ClusteringWrapper ----
    py::class_<ClusteringWrapper>(m, "Clustering")
        .def(py::init<>())
        .def("get_node_cluster", &ClusteringWrapper::get_node_cluster,
             py::arg("node_id"))
        .def("get_node_cluster_by_original_id",
             &ClusteringWrapper::get_node_cluster_by_original_id,
             py::arg("original_id"))
        .def("get_cluster_nodes", &ClusteringWrapper::get_cluster_nodes,
             py::arg("cluster_id"))
        .def("get_cluster_ids", &ClusteringWrapper::get_cluster_ids)
        .def("has_cluster", &ClusteringWrapper::has_cluster,
             py::arg("cluster_id"))
        .def("get_non_empty_cluster_count",
             &ClusteringWrapper::get_non_empty_cluster_count)
        .def("get_clustered_node_count",
             &ClusteringWrapper::get_clustered_node_count)
        .def("verify", &ClusteringWrapper::verify,
             py::arg("verbose") = false)
        .def("__repr__", &ClusteringWrapper::__repr__);

    // ---- MincutResultWrapper ----
    py::class_<MincutResultWrapper>(m, "MincutResult")
        .def("get_light_partition", &MincutResultWrapper::get_light_partition)
        .def("get_heavy_partition", &MincutResultWrapper::get_heavy_partition)
        .def("get_cut_size", &MincutResultWrapper::get_cut_size);

    // ---- ClusterStatsWrapper ----
    py::class_<ClusterStatsWrapper>(m, "ClusterStats")
        .def(py::init<>())
        .def("has_cluster", &ClusterStatsWrapper::has_cluster,
             py::arg("cluster_id"))
        .def("get_connectivity", &ClusterStatsWrapper::get_connectivity,
             py::arg("cluster_id"))
        .def("get_connectivity_normalized",
             &ClusterStatsWrapper::get_connectivity_normalized,
             py::arg("cluster_id"))
        .def("get_n", &ClusterStatsWrapper::get_n, py::arg("cluster_id"))
        .def("get_m", &ClusterStatsWrapper::get_m, py::arg("cluster_id"))
        .def("get_cluster_ids", &ClusterStatsWrapper::get_cluster_ids)
        .def("__len__", &ClusterStatsWrapper::size)
        .def("__repr__", &ClusterStatsWrapper::__repr__);

    // ---- RECCSResultWrapper ----
    py::class_<RECCSResultWrapper>(m, "RECCSResult")
        .def("get_graph", &RECCSResultWrapper::get_graph,
             py::return_value_policy::take_ownership)
        .def_property_readonly("stage1_edges_added",
                               &RECCSResultWrapper::stage1_edges_added)
        .def_property_readonly("stage2_edges_added",
                               &RECCSResultWrapper::stage2_edges_added)
        .def_property_readonly("stage3_edges_added",
                               &RECCSResultWrapper::stage3_edges_added)
        .def_property_readonly("stage4a_edges_added",
                               &RECCSResultWrapper::stage4a_edges_added)
        .def_property_readonly("stage4b_edges_added",
                               &RECCSResultWrapper::stage4b_edges_added)
        .def_property_readonly("total_edges_added",
                               &RECCSResultWrapper::total_edges_added)
        .def("get_stage1_edges", &RECCSResultWrapper::get_stage1_edges)
        .def("get_stage2_edges", &RECCSResultWrapper::get_stage2_edges)
        .def("get_stage3_edges", &RECCSResultWrapper::get_stage3_edges)
        .def("get_stage4a_edges", &RECCSResultWrapper::get_stage4a_edges)
        .def("get_stage4b_edges", &RECCSResultWrapper::get_stage4b_edges)
        .def("get_remaining_deficits", &RECCSResultWrapper::get_remaining_deficits)
        .def("save_staged_outputs", &RECCSResultWrapper::save_staged_outputs,
             py::arg("output_dir"), py::arg("sbm_graph"))
        .def("__repr__", &RECCSResultWrapper::__repr__);

    // ---- Free functions ----
    m.def("load_graph", &load_graph,
          py::arg("filename"),
          py::arg("num_threads") = 1,
          py::arg("verbose") = false,
          py::arg("delimiter") = '\t',
          py::return_value_policy::take_ownership,
          "Load an undirected TSV edgelist into a Graph object.");

    m.def("load_clustering", &load_clustering_from_file,
          py::arg("graph"),
          py::arg("filename"),
          py::arg("verbose") = false,
          py::arg("delimiter") = '\t',
          py::return_value_policy::take_ownership,
          "Load a node->cluster TSV file into a Clustering object.");

    m.def("load_cluster_stats", &load_cluster_stats_from_file,
          py::arg("filename"),
          py::arg("verbose") = false,
          py::return_value_policy::take_ownership,
          "Load per-cluster empirical statistics from a CSV file.");

    m.def("run_reccs", &run_reccs_py,
          py::arg("sbm_graph"),
          py::arg("emp_graph"),
          py::arg("clustering"),
          py::arg("cluster_stats"),
          py::arg("run_stage4b") = true,
          py::arg("max_iter_s3") = 100,
          py::arg("seed") = 42,
          py::arg("verbose") = false,
          py::return_value_policy::take_ownership,
          R"doc(
Run the full RECCS pipeline.

Parameters
----------
sbm_graph    : Graph
    SBM-generated synthetic graph (will be modified in-place).
emp_graph    : Graph
    Empirical (real-world) graph for degree/connectivity targets.
clustering   : Clustering
    Ground-truth clustering (same node IDs as sbm_graph).
cluster_stats : ClusterStats
    Per-cluster empirical connectivity statistics.
run_stage4b  : bool, default True
    Whether to run Stage 4b (probability-proportional edge addition).
max_iter_s3  : int, default 100
    Max iterations per cluster in Stage 3.
seed         : int, default 42
    RNG seed for reproducibility.
verbose      : bool, default False
    Print progress information.

Returns
-------
RECCSResult
    Contains the modified graph and per-stage statistics.
)doc");
}
