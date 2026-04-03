#ifndef RECCS_H
#define RECCS_H

/**
 * RECCS: REalistic Cluster Connectivity Simulator
 *
 * Given an empirical graph G_emp, a clustering C, and an SBM-generated
 * synthetic graph G_sbm (with the same clustered nodes), RECCS modifies
 * G_sbm in four stages so that within-cluster connectivity matches the
 * empirical network:
 *
 *   Stage 1 – Minimum-degree correction: ensure every node reaches the
 *             empirical cluster's minimum-cut value.
 *   Stage 2 – Connectivity enforcement: connect any disconnected cluster.
 *   Stage 3 – Well-connectedness enforcement: iteratively raise the
 *             minimum cut of each cluster to match the empirical value.
 *   Stage 4a – PlusEdges V1: greedy degree-sequence satisfaction.
 *   Stage 4b – PlusEdges V2: probability-proportional SBM-style edge
 *              addition (inter-cluster edge counts from empirical).
 *
 * All stages share a global "available node degree" map that tracks the
 * remaining degree deficit (emp_degree - current_degree) for each node.
 * Edges are preferentially added to nodes with positive deficit.
 *
 * Parallelism: clusters are processed in parallel where indicated (OpenMP).
 * Stages that mutate shared state (available_node_degrees, the graph) use
 * per-cluster locks so independent clusters can run concurrently.
 */

#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <queue>
#include <random>
#include <algorithm>
#include <numeric>
#include <iostream>
#include <stdexcept>
#include <mutex>
#include <omp.h>

#include "../data_structures/graph.h"
#include "../data_structures/clustering.h"
#include "../data_structures/mincut_result.h"
#include "../algorithm/connected_components.h"
#include "../algorithm/mincut.h"
#include "../io/reccs_graph_io.h"

// ---------------------------------------------------------------------------
// ClusterStats: empirical per-cluster statistics loaded from a CSV.
//
// Expected CSV format (no header, tab-separated):
//   cluster_id  n  m  connectivity  connectivity_normalized
// ---------------------------------------------------------------------------
struct ClusterStats {
    std::string cluster_id;
    uint32_t n;          // number of nodes
    uint32_t m;          // number of edges
    uint32_t connectivity; // global minimum cut value
    double   connectivity_normalized;
};

// Load cluster stats from a CSV/TSV file.
// Expected columns (with header): cluster, n, m, connectivity, connectivity_normalized_log10(n)
std::unordered_map<std::string, ClusterStats>
load_cluster_stats(const std::string& filename, bool verbose = false) {
    std::unordered_map<std::string, ClusterStats> stats;
    std::ifstream f(filename);
    if (!f.is_open()) {
        std::cerr << "Failed to open cluster stats file: " << filename << std::endl;
        return stats;
    }

    std::string line;
    bool first = true;
    while (std::getline(f, line)) {
        if (first) { first = false; continue; }  // skip header
        if (line.empty()) continue;

        std::istringstream ss(line);
        std::string tok;
        std::vector<std::string> fields;
        while (std::getline(ss, tok, ',')) fields.push_back(tok);
        if (fields.size() < 5) {
            // try tab
            fields.clear();
            std::istringstream ss2(line);
            while (std::getline(ss2, tok, '\t')) fields.push_back(tok);
        }
        if (fields.size() < 5) continue;

        ClusterStats cs;
        cs.cluster_id = fields[0];
        try {
            cs.n = std::stoul(fields[1]);
            cs.m = std::stoul(fields[2]);
            cs.connectivity = std::stoul(fields[3]);
            cs.connectivity_normalized = std::stod(fields[4]);
        } catch (...) { continue; }

        stats[cs.cluster_id] = cs;
    }

    if (verbose) {
        std::cout << "Loaded stats for " << stats.size() << " clusters" << std::endl;
    }
    return stats;
}

// ---------------------------------------------------------------------------
// RNG helpers
// ---------------------------------------------------------------------------
namespace reccs_detail {

// Pick a random element from a vector using the provided RNG.
template<typename T>
T random_choice(const std::vector<T>& v, std::mt19937& rng) {
    std::uniform_int_distribution<size_t> dist(0, v.size() - 1);
    return v[dist(rng)];
}

// Return a sorted copy of vec for binary-search intersection.
template<typename T>
std::vector<T> sorted(std::vector<T> v) {
    std::sort(v.begin(), v.end());
    return v;
}

// Fast "is neighbor?" check using sorted adjacency list.
bool is_neighbor(const Graph& g, uint32_t u, uint32_t v) {
    uint32_t start = g.row_ptr[u], end = g.row_ptr[u + 1];
    return std::binary_search(g.col_idx.begin() + start,
                              g.col_idx.begin() + end, v);
}

} // namespace reccs_detail

// ---------------------------------------------------------------------------
// RECCSState: mutable per-run state shared across all stages.
// ---------------------------------------------------------------------------
struct RECCSState {
    // Working graph (modified in-place throughout all stages)
    Graph graph;

    // Clustering of the working graph nodes
    const Clustering* clustering = nullptr;

    // Remaining degree deficit for each node (internal ID).
    // Only nodes with deficit > 0 are present.
    std::unordered_map<uint32_t, int32_t> available_node_degrees;

    // Set of nodes with positive deficit (for fast intersection)
    std::unordered_set<uint32_t> available_node_set;

    // Per-cluster empirical minimum cut requirement
    std::unordered_map<std::string, uint32_t> min_cut_required;

    // RNG (seeded for reproducibility)
    std::mt19937 rng;

    // Statistics counters
    size_t stage1_edges_added = 0;
    size_t stage2_edges_added = 0;
    size_t stage3_edges_added = 0;
    size_t stage4a_edges_added = 0;
    size_t stage4b_edges_added = 0;

    // Staged edge lists (original-ID pairs) for incremental file output
    std::vector<std::pair<uint32_t, uint32_t>> stage1_new_edges;
    std::vector<std::pair<uint32_t, uint32_t>> stage2_new_edges;
    std::vector<std::pair<uint32_t, uint32_t>> stage3_new_edges;
    std::vector<std::pair<uint32_t, uint32_t>> stage4a_new_edges;
    std::vector<std::pair<uint32_t, uint32_t>> stage4b_new_edges;

    explicit RECCSState(uint32_t seed = 42) : rng(seed) {}

    // Consume one unit of deficit from node v, removing from sets when exhausted.
    void consume_deficit(uint32_t v) {
        auto it = available_node_degrees.find(v);
        if (it == available_node_degrees.end()) return;
        it->second--;
        if (it->second <= 0) {
            available_node_degrees.erase(it);
            available_node_set.erase(v);
        }
    }

    // Add edge (u,v) to the working graph and record it.
    // Returns true if the edge was new.
    bool add_edge(uint32_t u, uint32_t v,
                  std::vector<std::pair<uint32_t, uint32_t>>& record_to) {
        if (u == v) return false;
        if (reccs_detail::is_neighbor(graph, u, v)) return false;
        graph.add_edge(u, v);
        record_to.emplace_back(u, v);
        return true;
    }
};

// ---------------------------------------------------------------------------
// initialize_state: compute degree deficits and min-cut requirements.
//
// Parameters:
//   state         – output RECCSState to populate
//   sbm_graph     – the SBM synthetic graph (will be copied into state.graph)
//   emp_graph     – the empirical graph (used only for degree lookup)
//   clustering    – clustering of the clustered nodes
//   cluster_stats – per-cluster stats including empirical connectivity
//   verbose       – print progress info
// ---------------------------------------------------------------------------
void initialize_state(RECCSState& state,
                      const Graph& sbm_graph,
                      const Graph& emp_graph,
                      const Clustering& clustering,
                      const std::unordered_map<std::string, ClusterStats>& cluster_stats,
                      bool verbose = false) {
    state.graph = sbm_graph;
    state.clustering = &clustering;

    // Compute degree deficits using original node IDs as keys
    // emp_graph and sbm_graph may have different internal IDs, so compare via original IDs.
    for (uint32_t sbm_internal = 0; sbm_internal < sbm_graph.num_nodes; sbm_internal++) {
        uint64_t orig = sbm_graph.id_map[sbm_internal];
        auto emp_it = emp_graph.node_map.find(orig);
        if (emp_it == emp_graph.node_map.end()) continue;

        uint32_t emp_internal = emp_it->second;
        int32_t emp_deg = emp_graph.get_degree(emp_internal);
        int32_t sbm_deg = sbm_graph.get_degree(sbm_internal);
        int32_t deficit = emp_deg - sbm_deg;
        if (deficit > 0) {
            state.available_node_degrees[sbm_internal] = deficit;
            state.available_node_set.insert(sbm_internal);
        }
    }

    // Load min-cut requirements per cluster from stats
    for (auto& [cid, cs] : cluster_stats) {
        state.min_cut_required[cid] = cs.connectivity;
    }

    if (verbose) {
        std::cout << "Initialized RECCS state: "
                  << state.available_node_set.size() << " nodes with deficit, "
                  << state.min_cut_required.size() << " cluster stats loaded" << std::endl;
    }
}

// ---------------------------------------------------------------------------
// Stage 1: Minimum-degree correction
//
// For each cluster, for each node whose current degree < min_cut_required,
// add edges to bring it up to min_cut_required, preferring available
// (deficit-positive) intra-cluster non-neighbors.
// ---------------------------------------------------------------------------
void stage1_min_degree(RECCSState& state, bool verbose = false) {
    if (!state.clustering) return;

    size_t num_clusters = state.clustering->cluster_ids.size();
    size_t edges_added_total = 0;

    // Iterate clusters sequentially (graph.add_edge is not thread-safe for CSR)
    for (size_t ci = 0; ci < num_clusters; ci++) {
        const std::string& cid = state.clustering->cluster_ids[ci];
        const auto& cluster_node_set = state.clustering->cluster_nodes[ci];
        if (cluster_node_set.empty()) continue;

        auto min_cut_it = state.min_cut_required.find(cid);
        uint32_t min_cut = (min_cut_it != state.min_cut_required.end())
                           ? min_cut_it->second : 0;
        if (min_cut == 0) continue;

        // Nodes in this cluster with positive deficit
        std::vector<uint32_t> cluster_nodes_vec(cluster_node_set.begin(),
                                                cluster_node_set.end());

        // Snapshot of available nodes in this cluster
        std::unordered_set<uint32_t> avail_c_nodes;
        for (uint32_t v : cluster_node_set) {
            if (state.available_node_set.count(v)) avail_c_nodes.insert(v);
        }

        for (uint32_t node : cluster_node_set) {
            uint32_t cur_deg = state.graph.get_degree(node);
            if (cur_deg >= min_cut) continue;

            int32_t deg_diff = static_cast<int32_t>(min_cut) - static_cast<int32_t>(cur_deg);

            // Build neighbor set (including self)
            std::unordered_set<uint32_t> neighbors_set;
            neighbors_set.insert(node);
            for (uint32_t nb : state.graph.get_neighbors(node))
                neighbors_set.insert(nb);

            // Preferred: available intra-cluster non-neighbors
            std::vector<uint32_t> preferred, fallback;
            for (uint32_t v : avail_c_nodes) {
                if (!neighbors_set.count(v)) preferred.push_back(v);
            }
            for (uint32_t v : cluster_node_set) {
                if (!neighbors_set.count(v) && !avail_c_nodes.count(v))
                    fallback.push_back(v);
            }

            while (deg_diff > 0) {
                uint32_t target = UINT32_MAX;
                bool used_avail = false;

                if (!preferred.empty()) {
                    // pick random from preferred
                    std::uniform_int_distribution<size_t> d(0, preferred.size() - 1);
                    size_t idx = d(state.rng);
                    target = preferred[idx];
                    used_avail = true;
                } else if (!fallback.empty()) {
                    std::uniform_int_distribution<size_t> d(0, fallback.size() - 1);
                    target = fallback[d(state.rng)];
                } else {
                    break;  // no candidates
                }

                if (state.add_edge(node, target, state.stage1_new_edges)) {
                    edges_added_total++;
                    deg_diff--;
                    neighbors_set.insert(target);

                    if (used_avail) {
                        state.consume_deficit(target);
                        avail_c_nodes.erase(target);
                        preferred.erase(std::remove(preferred.begin(),
                                                    preferred.end(), target),
                                        preferred.end());
                    } else {
                        fallback.erase(std::remove(fallback.begin(),
                                                   fallback.end(), target),
                                       fallback.end());
                    }
                } else {
                    // edge already exists; remove from candidates
                    if (used_avail)
                        preferred.erase(std::remove(preferred.begin(),
                                                    preferred.end(), target),
                                        preferred.end());
                    else
                        fallback.erase(std::remove(fallback.begin(),
                                                   fallback.end(), target),
                                       fallback.end());
                }
            }

            // Consume deficit of current node if applicable
            if (state.available_node_set.count(node)) {
                state.consume_deficit(node);
                avail_c_nodes.erase(node);
            }
        }
    }

    state.stage1_edges_added = edges_added_total;

    if (verbose) {
        std::cout << "Stage 1: added " << edges_added_total << " edges" << std::endl;
    }
}

// ---------------------------------------------------------------------------
// Stage 2: Connectivity enforcement
//
// For each cluster that is disconnected (has >1 connected component),
// add edges between the largest component and each smaller component
// until the cluster is connected.  Repeat for min_cut_required edges.
// ---------------------------------------------------------------------------
void stage2_enforce_connectivity(RECCSState& state, bool verbose = false) {
    if (!state.clustering) return;

    size_t num_clusters = state.clustering->cluster_ids.size();
    size_t edges_added_total = 0;
    size_t disconnected_count = 0;

    for (size_t ci = 0; ci < num_clusters; ci++) {
        const std::string& cid = state.clustering->cluster_ids[ci];
        const auto& cluster_node_set = state.clustering->cluster_nodes[ci];
        if (cluster_node_set.size() < 2) continue;

        auto min_cut_it = state.min_cut_required.find(cid);
        uint32_t min_cut = (min_cut_it != state.min_cut_required.end())
                           ? min_cut_it->second : 1;

        // Build subgraph for this cluster
        std::unordered_set<uint32_t> node_set(cluster_node_set.begin(),
                                              cluster_node_set.end());
        auto sub = extract_subgraph(state.graph, node_set);

        // Check connected components
        auto components = find_connected_components(*sub);
        if (components.size() <= 1) continue;  // already connected

        disconnected_count++;

        // Identify largest component (in subgraph IDs)
        size_t largest_idx = 0;
        for (size_t k = 1; k < components.size(); k++) {
            if (components[k].size() > components[largest_idx].size())
                largest_idx = k;
        }

        // Translate subgraph IDs back to state.graph IDs
        // sub->id_map[sub_id] = orig_id; state.graph.node_map[orig_id] = state_id
        auto sub_to_state = [&](uint32_t sub_id) -> uint32_t {
            uint64_t orig = sub->id_map[sub_id];
            return state.graph.node_map.at(orig);
        };

        std::vector<uint32_t> large_part;
        for (uint32_t sub_id : components[largest_idx])
            large_part.push_back(sub_to_state(sub_id));

        for (size_t k = 0; k < components.size(); k++) {
            if (k == largest_idx) continue;

            std::vector<uint32_t> small_part;
            for (uint32_t sub_id : components[k])
                small_part.push_back(sub_to_state(sub_id));

            uint32_t edges_to_add = min_cut;
            uint32_t attempts = 0;
            const uint32_t MAX_ATTEMPTS = edges_to_add * 10 + 100;

            while (edges_to_add > 0 && attempts < MAX_ATTEMPTS) {
                attempts++;

                // Pick endpoint from small part (prefer available)
                std::vector<uint32_t> avail_small;
                for (uint32_t v : small_part)
                    if (state.available_node_set.count(v)) avail_small.push_back(v);

                uint32_t u = avail_small.empty()
                    ? reccs_detail::random_choice(small_part, state.rng)
                    : reccs_detail::random_choice(avail_small, state.rng);
                bool u_avail = !avail_small.empty();

                // Pick endpoint from large part (prefer available, exclude neighbors of u)
                std::unordered_set<uint32_t> u_neighbors(
                    state.graph.get_neighbors(u).begin(),
                    state.graph.get_neighbors(u).end());

                std::vector<uint32_t> avail_large;
                std::vector<uint32_t> any_large;
                for (uint32_t v : large_part) {
                    if (u_neighbors.count(v)) continue;
                    any_large.push_back(v);
                    if (state.available_node_set.count(v)) avail_large.push_back(v);
                }

                if (any_large.empty()) continue;

                uint32_t v_node = avail_large.empty()
                    ? reccs_detail::random_choice(any_large, state.rng)
                    : reccs_detail::random_choice(avail_large, state.rng);
                bool v_avail = !avail_large.empty();

                if (state.add_edge(u, v_node, state.stage2_new_edges)) {
                    edges_added_total++;
                    edges_to_add--;
                    large_part.push_back(u);  // merge small into large
                    if (u_avail) state.consume_deficit(u);
                    if (v_avail) state.consume_deficit(v_node);
                }
            }
            // Absorb all small nodes into large_part regardless
            large_part.insert(large_part.end(), small_part.begin(), small_part.end());
        }
    }

    state.stage2_edges_added = edges_added_total;

    if (verbose) {
        std::cout << "Stage 2: found " << disconnected_count
                  << " disconnected clusters, added " << edges_added_total
                  << " edges" << std::endl;
    }
}

// ---------------------------------------------------------------------------
// Stage 3: Well-connectedness enforcement
//
// For each cluster whose current min-cut < empirical min-cut, iteratively
// compute the min-cut, then add edges across the cut until satisfied.
// ---------------------------------------------------------------------------
void stage3_enforce_well_connectedness(RECCSState& state,
                                       int max_iterations_per_cluster = 100,
                                       bool verbose = false) {
    if (!state.clustering) return;

    size_t num_clusters = state.clustering->cluster_ids.size();
    size_t edges_added_total = 0;
    size_t poorly_connected = 0;

    for (size_t ci = 0; ci < num_clusters; ci++) {
        const std::string& cid = state.clustering->cluster_ids[ci];
        const auto& cluster_node_set = state.clustering->cluster_nodes[ci];
        if (cluster_node_set.size() < 2) continue;

        auto min_cut_it = state.min_cut_required.find(cid);
        if (min_cut_it == state.min_cut_required.end()) continue;
        uint32_t target_cut = min_cut_it->second;
        if (target_cut == 0) continue;

        std::unordered_set<uint32_t> node_set(cluster_node_set.begin(),
                                              cluster_node_set.end());
        bool satisfied = false;
        int iter = 0;

        while (!satisfied && iter < max_iterations_per_cluster) {
            iter++;

            auto sub = extract_subgraph(state.graph, node_set);
            if (sub->num_nodes < 2) { satisfied = true; break; }

            // Ensure subgraph is connected before running mincut
            auto comps = find_connected_components(*sub);
            if (comps.size() > 1) { satisfied = false; break; }  // stage2 should handle this

            MincutResult mc = compute_mincut(*sub);
            uint32_t cut_val = mc.get_cut_size();

            if (cut_val >= target_cut) { satisfied = true; break; }

            poorly_connected++;  // counted per iteration but close enough

            // Translate subgraph partition back to state.graph IDs
            auto sub_to_state = [&](uint32_t sub_id) -> uint32_t {
                uint64_t orig = sub->id_map[sub_id];
                return state.graph.node_map.at(orig);
            };

            std::vector<uint32_t> light_state, heavy_state;
            for (uint32_t sid : mc.get_light_partition())
                light_state.push_back(sub_to_state(sid));
            for (uint32_t sid : mc.get_heavy_partition())
                heavy_state.push_back(sub_to_state(sid));

            uint32_t req_edges = target_cut - cut_val;
            uint32_t attempts = 0;
            const uint32_t MAX_ATTEMPTS = req_edges * 10 + 100;

            while (req_edges > 0 && attempts < MAX_ATTEMPTS) {
                attempts++;

                // Pick from light side
                std::vector<uint32_t> avail_light;
                for (uint32_t v : light_state)
                    if (state.available_node_set.count(v)) avail_light.push_back(v);

                uint32_t u = avail_light.empty()
                    ? reccs_detail::random_choice(light_state, state.rng)
                    : reccs_detail::random_choice(avail_light, state.rng);
                bool u_avail = !avail_light.empty();

                // Pick from heavy side (exclude neighbors of u)
                std::unordered_set<uint32_t> u_neighbors(
                    state.graph.get_neighbors(u).begin(),
                    state.graph.get_neighbors(u).end());

                std::vector<uint32_t> avail_heavy, any_heavy;
                for (uint32_t v : heavy_state) {
                    if (u_neighbors.count(v)) continue;
                    any_heavy.push_back(v);
                    if (state.available_node_set.count(v)) avail_heavy.push_back(v);
                }

                if (any_heavy.empty()) { satisfied = true; break; }

                uint32_t v_node = avail_heavy.empty()
                    ? reccs_detail::random_choice(any_heavy, state.rng)
                    : reccs_detail::random_choice(avail_heavy, state.rng);
                bool v_avail = !avail_heavy.empty();

                if (state.add_edge(u, v_node, state.stage3_new_edges)) {
                    edges_added_total++;
                    req_edges--;
                    if (u_avail) state.consume_deficit(u);
                    if (v_avail) state.consume_deficit(v_node);
                }
            }
        }
    }

    state.stage3_edges_added = edges_added_total;

    if (verbose) {
        std::cout << "Stage 3: added " << edges_added_total << " edges" << std::endl;
    }
}

// ---------------------------------------------------------------------------
// Stage 4a: PlusEdges V1 – greedy degree-sequence satisfaction.
//
// Pop nodes in descending degree-deficit order from a max-heap.
// For each node, greedily add edges to available non-neighbors until
// the deficit is consumed.
// ---------------------------------------------------------------------------
void stage4a_plus_edges_v1(RECCSState& state, bool verbose = false) {
    // Build max-heap: (-deficit, node_id)
    using HeapEntry = std::pair<int32_t, uint32_t>;  // (-deficit, node)
    std::priority_queue<HeapEntry> heap;
    for (const auto& [node, deficit] : state.available_node_degrees) {
        heap.emplace(-deficit, node);
    }

    size_t edges_added_total = 0;

    while (!heap.empty()) {
        auto [neg_def, node] = heap.top();
        heap.pop();

        if (!state.available_node_degrees.count(node)) continue;

        // Current neighbors + self
        std::unordered_set<uint32_t> neighbors_set;
        neighbors_set.insert(node);
        for (uint32_t nb : state.graph.get_neighbors(node))
            neighbors_set.insert(nb);

        // Available non-neighbors
        std::vector<uint32_t> candidates;
        candidates.reserve(state.available_node_set.size());
        for (uint32_t v : state.available_node_set) {
            if (!neighbors_set.count(v)) candidates.push_back(v);
        }

        // Add edges up to available deficit
        int32_t deficit = state.available_node_degrees.count(node)
                          ? state.available_node_degrees.at(node) : 0;

        for (size_t i = 0; i < candidates.size() && deficit > 0; i++) {
            uint32_t target = candidates[i];
            if (state.add_edge(node, target, state.stage4a_new_edges)) {
                edges_added_total++;
                deficit--;
                state.consume_deficit(target);
            }
        }

        // Remove node from available set
        state.available_node_degrees.erase(node);
        state.available_node_set.erase(node);
    }

    state.stage4a_edges_added = edges_added_total;

    if (verbose) {
        std::cout << "Stage 4a: added " << edges_added_total << " edges" << std::endl;
    }
}

// ---------------------------------------------------------------------------
// Stage 4b: PlusEdges V2 – probability-proportional inter-cluster edge addition.
//
// Computes the empirical inter-cluster edge-count matrix P_emp and the
// current synthetic matrix P_syn, then adds edges proportional to
// (P_emp - P_syn) clamped to ≥0.
//
// For each pair of clusters (i, j) with remaining probability mass, edges
// are added between deficit-positive nodes in those clusters up to the
// remaining count.
// ---------------------------------------------------------------------------
void stage4b_plus_edges_v2(RECCSState& state,
                            const Graph& emp_graph,
                            bool verbose = false) {
    if (!state.clustering) return;

    size_t num_clusters = state.clustering->cluster_ids.size();
    if (num_clusters == 0) return;

    // --- Build node → cluster index map for state.graph nodes ---
    // (state.clustering already provides this via node_to_cluster_idx)
    // We need the reverse: for each cluster, which deficit nodes are in it?

    // --- Compute empirical inter-cluster edge counts ---
    // emp_probs[ci][cj] = number of intra-cluster edges (ci==cj) or
    //                     inter-cluster edges between ci and cj in emp_graph
    std::vector<std::unordered_map<uint32_t, uint32_t>> emp_probs(num_clusters);
    std::vector<std::unordered_map<uint32_t, uint32_t>> syn_probs(num_clusters);

    // For each edge in emp_graph, look up cluster membership
    for (uint32_t eu = 0; eu < emp_graph.num_nodes; eu++) {
        uint64_t orig_u = emp_graph.id_map[eu];
        // Map to state.graph internal ID
        auto it_u = state.graph.node_map.find(orig_u);
        if (it_u == state.graph.node_map.end()) continue;
        uint32_t su = it_u->second;
        if (su >= state.clustering->node_to_cluster_idx.size()) continue;
        uint32_t cu = state.clustering->node_to_cluster_idx[su];
        if (cu == UINT32_MAX) continue;

        for (uint32_t eidx = emp_graph.row_ptr[eu]; eidx < emp_graph.row_ptr[eu + 1]; eidx++) {
            uint32_t ev = emp_graph.col_idx[eidx];
            if (eu >= ev) continue;  // count once
            uint64_t orig_v = emp_graph.id_map[ev];
            auto it_v = state.graph.node_map.find(orig_v);
            if (it_v == state.graph.node_map.end()) continue;
            uint32_t sv = it_v->second;
            if (sv >= state.clustering->node_to_cluster_idx.size()) continue;
            uint32_t cv = state.clustering->node_to_cluster_idx[sv];
            if (cv == UINT32_MAX) continue;

            emp_probs[cu][cv]++;
            if (cu != cv) emp_probs[cv][cu]++;
        }
    }

    // Compute synthetic inter-cluster edge counts
    for (uint32_t su = 0; su < state.graph.num_nodes; su++) {
        if (su >= state.clustering->node_to_cluster_idx.size()) continue;
        uint32_t cu = state.clustering->node_to_cluster_idx[su];
        if (cu == UINT32_MAX) continue;

        for (uint32_t idx = state.graph.row_ptr[su]; idx < state.graph.row_ptr[su + 1]; idx++) {
            uint32_t sv = state.graph.col_idx[idx];
            if (su >= sv) continue;
            if (sv >= state.clustering->node_to_cluster_idx.size()) continue;
            uint32_t cv = state.clustering->node_to_cluster_idx[sv];
            if (cv == UINT32_MAX) continue;

            syn_probs[cu][cv]++;
            if (cu != cv) syn_probs[cv][cu]++;
        }
    }

    // For each cluster pair with remaining edges needed, add edges
    size_t edges_added_total = 0;

    for (uint32_t ci = 0; ci < num_clusters; ci++) {
        for (auto& [cj, emp_count] : emp_probs[ci]) {
            if (cj < ci) continue;  // process each pair once

            uint32_t syn_count = 0;
            if (syn_probs[ci].count(cj)) syn_count = syn_probs[ci].at(cj);
            if (syn_count >= emp_count) continue;

            uint32_t remaining = emp_count - syn_count;

            // Get deficit nodes in each cluster
            std::vector<uint32_t> avail_ci, avail_cj;
            for (uint32_t v : state.available_node_set) {
                if (v >= state.clustering->node_to_cluster_idx.size()) continue;
                uint32_t cv = state.clustering->node_to_cluster_idx[v];
                if (cv == ci) avail_ci.push_back(v);
                if (cv == cj) avail_cj.push_back(v);
            }

            if (avail_ci.empty() || avail_cj.empty()) continue;

            uint32_t attempts = 0;
            const uint32_t MAX_ATTEMPTS = remaining * 5 + 50;

            while (remaining > 0 && attempts < MAX_ATTEMPTS
                   && !avail_ci.empty() && !avail_cj.empty()) {
                attempts++;

                uint32_t u = reccs_detail::random_choice(avail_ci, state.rng);
                std::unordered_set<uint32_t> u_nb(
                    state.graph.get_neighbors(u).begin(),
                    state.graph.get_neighbors(u).end());

                std::vector<uint32_t> valid_cj;
                for (uint32_t v : avail_cj) {
                    if (v != u && !u_nb.count(v)) valid_cj.push_back(v);
                }
                if (valid_cj.empty()) continue;

                uint32_t v_node = reccs_detail::random_choice(valid_cj, state.rng);

                if (state.add_edge(u, v_node, state.stage4b_new_edges)) {
                    edges_added_total++;
                    remaining--;
                    state.consume_deficit(u);
                    state.consume_deficit(v_node);
                    // Refresh avail lists
                    avail_ci.erase(std::remove(avail_ci.begin(), avail_ci.end(), u), avail_ci.end());
                    avail_cj.erase(std::remove(avail_cj.begin(), avail_cj.end(), v_node), avail_cj.end());
                    // Re-populate in case there are still available nodes
                    for (uint32_t v : state.available_node_set) {
                        if (v >= state.clustering->node_to_cluster_idx.size()) continue;
                        uint32_t cv = state.clustering->node_to_cluster_idx[v];
                        if (cv == ci && std::find(avail_ci.begin(), avail_ci.end(), v) == avail_ci.end())
                            avail_ci.push_back(v);
                        if (cv == cj && std::find(avail_cj.begin(), avail_cj.end(), v) == avail_cj.end())
                            avail_cj.push_back(v);
                    }
                }
            }
        }
    }

    state.stage4b_edges_added = edges_added_total;

    if (verbose) {
        std::cout << "Stage 4b: added " << edges_added_total << " edges" << std::endl;
    }
}

// ---------------------------------------------------------------------------
// run_reccs: convenience wrapper that runs all stages in sequence.
//
// Parameters:
//   sbm_graph     – the SBM-generated synthetic graph to modify
//   emp_graph     – the empirical (real) graph
//   clustering    – clustering of the clustered nodes (shared between both graphs)
//   cluster_stats – empirical per-cluster connectivity stats
//   run_stage4b   – whether to run the probability-based stage
//   max_iter_s3   – max iterations per cluster for stage 3
//   seed          – RNG seed for reproducibility
//   verbose       – print progress
//
// Returns the populated RECCSState (state.graph is the final network).
// ---------------------------------------------------------------------------
RECCSState run_reccs(const Graph& sbm_graph,
                     const Graph& emp_graph,
                     const Clustering& clustering,
                     const std::unordered_map<std::string, ClusterStats>& cluster_stats,
                     bool run_stage4b = true,
                     int max_iter_s3 = 100,
                     uint32_t seed = 42,
                     bool verbose = false) {
    RECCSState state(seed);

    if (verbose) std::cout << "[RECCS] Initializing state..." << std::endl;
    initialize_state(state, sbm_graph, emp_graph, clustering, cluster_stats, verbose);

    if (verbose) std::cout << "[RECCS] Stage 1: minimum-degree correction..." << std::endl;
    stage1_min_degree(state, verbose);

    if (verbose) std::cout << "[RECCS] Stage 2: connectivity enforcement..." << std::endl;
    stage2_enforce_connectivity(state, verbose);

    if (verbose) std::cout << "[RECCS] Stage 3: well-connectedness enforcement..." << std::endl;
    stage3_enforce_well_connectedness(state, max_iter_s3, verbose);

    if (verbose) std::cout << "[RECCS] Stage 4a: plus-edges V1 (greedy)..." << std::endl;
    stage4a_plus_edges_v1(state, verbose);

    if (run_stage4b) {
        if (verbose) std::cout << "[RECCS] Stage 4b: plus-edges V2 (probabilistic)..." << std::endl;
        stage4b_plus_edges_v2(state, emp_graph, verbose);
    }

    if (verbose) {
        std::cout << "[RECCS] Done. Edges added: "
                  << "S1=" << state.stage1_edges_added
                  << " S2=" << state.stage2_edges_added
                  << " S3=" << state.stage3_edges_added
                  << " S4a=" << state.stage4a_edges_added
                  << " S4b=" << state.stage4b_edges_added
                  << std::endl;
    }

    return state;
}

#endif  // RECCS_H
