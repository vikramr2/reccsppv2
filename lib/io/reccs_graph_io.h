#ifndef RECCS_GRAPH_IO_H
#define RECCS_GRAPH_IO_H

#include <string>
#include <vector>
#include <fstream>
#include <iostream>
#include <chrono>
#include <unordered_set>
#include <memory>
#include <omp.h>

#include "../data_structures/graph.h"
#include "mapped_file.h"

// Load an undirected TSV edgelist using memory-mapped I/O.
// Format: two tab-separated node IDs per line, no header.
Graph load_undirected_tsv_edgelist_parallel(const std::string& filename,
                                            int num_threads = 1,
                                            bool verbose = false,
                                            bool skip_header = false,
                                            char delimiter = '\t') {
    Graph g;
    g.row_ptr.push_back(0);

    MappedFile file;
    if (!file.open(filename)) {
        std::cerr << "Failed to open graph file: " << filename << std::endl;
        return g;
    }

    const char* data = file.data();
    size_t file_size = file.size();
    const char* ptr = data;
    const char* end = data + file_size;

    if (skip_header && file_size > 0) {
        while (ptr < end && *ptr != '\n') ptr++;
        if (ptr < end) ptr++;
    }

    if (verbose) {
        std::cout << "Loading graph from: " << filename << std::endl;
        std::cout << "File size: " << file_size / 1024 << " KB" << std::endl;
    }

    auto start_time = std::chrono::steady_clock::now();

    // Parse all edges collecting original node IDs
    std::vector<std::pair<uint64_t, uint64_t>> raw_edges;
    raw_edges.reserve(file_size / 10);

    while (ptr < end) {
        while (ptr < end && (*ptr == ' ' || *ptr == '\r' || *ptr == '\n' || *ptr == '\t')) ptr++;
        if (ptr >= end) break;

        if (*ptr < '0' || *ptr > '9') {
            while (ptr < end && *ptr != '\n') ptr++;
            continue;
        }
        uint64_t u = 0;
        while (ptr < end && *ptr >= '0' && *ptr <= '9') {
            u = u * 10 + (*ptr - '0');
            ptr++;
        }

        while (ptr < end && (*ptr == delimiter || *ptr == ' ')) ptr++;

        if (ptr >= end || *ptr < '0' || *ptr > '9') {
            while (ptr < end && *ptr != '\n') ptr++;
            if (ptr < end) ptr++;
            continue;
        }
        uint64_t v = 0;
        while (ptr < end && *ptr >= '0' && *ptr <= '9') {
            v = v * 10 + (*ptr - '0');
            ptr++;
        }

        while (ptr < end && *ptr != '\n') ptr++;
        if (ptr < end) ptr++;

        if (u == v) continue;
        raw_edges.emplace_back(u, v);
    }

    if (verbose) {
        std::cout << "Parsed " << raw_edges.size() << " raw edges" << std::endl;
    }

    // Assign internal IDs to unique node IDs
    std::unordered_map<uint64_t, uint32_t> node_map;
    node_map.reserve(raw_edges.size() * 2);
    for (const auto& [u, v] : raw_edges) {
        if (!node_map.count(u)) { uint32_t id = node_map.size(); node_map[u] = id; }
        if (!node_map.count(v)) { uint32_t id = node_map.size(); node_map[v] = id; }
    }

    size_t n = node_map.size();
    g.num_nodes = n;
    g.node_map = std::move(node_map);
    g.id_map.resize(n);
    for (const auto& [orig, intern] : g.node_map) {
        g.id_map[intern] = orig;
    }

    // Count degrees for CSR
    std::vector<uint32_t> degree(n, 0);
    for (const auto& [u, v] : raw_edges) {
        degree[g.node_map[u]]++;
        degree[g.node_map[v]]++;
    }

    g.row_ptr.resize(n + 1);
    g.row_ptr[0] = 0;
    for (size_t i = 0; i < n; i++) g.row_ptr[i + 1] = g.row_ptr[i] + degree[i];

    g.col_idx.resize(g.row_ptr[n]);
    std::vector<uint32_t> pos(g.row_ptr.begin(), g.row_ptr.begin() + n);

    for (const auto& [u, v] : raw_edges) {
        uint32_t ui = g.node_map[u], vi = g.node_map[v];
        g.col_idx[pos[ui]++] = vi;
        g.col_idx[pos[vi]++] = ui;
    }

    g.num_edges = raw_edges.size();
    clean_graph_parallel(g, num_threads, false);

    if (verbose) {
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start_time);
        std::cout << "Loaded: " << g.num_nodes << " nodes, " << g.num_edges
                  << " edges in " << elapsed.count() / 1000.0 << "s" << std::endl;
    }

    return g;
}

// Save a graph as an undirected TSV edgelist using original node IDs.
void save_graph_edgelist(const std::string& filename, const Graph& g, bool verbose = false) {
    std::ofstream out(filename);
    if (!out.is_open()) {
        std::cerr << "Failed to open output file: " << filename << std::endl;
        return;
    }

    size_t written = 0;
    for (uint32_t u = 0; u < g.num_nodes; u++) {
        for (uint32_t idx = g.row_ptr[u]; idx < g.row_ptr[u + 1]; idx++) {
            uint32_t v = g.col_idx[idx];
            if (u < v) {
                out << g.id_map[u] << '\t' << g.id_map[v] << '\n';
                written++;
            }
        }
    }

    if (verbose) {
        std::cout << "Saved " << written << " edges to " << filename << std::endl;
    }
}

// Extract an induced subgraph over a set of internal node IDs.
// The subgraph gets fresh internal IDs 0..k-1 but preserves original IDs via id_map/node_map.
std::shared_ptr<Graph> extract_subgraph(const Graph& g,
                                        const std::unordered_set<uint32_t>& node_set) {
    auto sub = std::make_shared<Graph>();

    std::unordered_map<uint32_t, uint32_t> remap;
    remap.reserve(node_set.size());
    for (uint32_t old_id : node_set) {
        uint32_t new_id = remap.size();
        remap[old_id] = new_id;
        uint64_t orig = g.id_map[old_id];
        sub->id_map.push_back(orig);
        sub->node_map[orig] = new_id;
    }

    size_t k = remap.size();
    sub->num_nodes = k;
    sub->row_ptr.resize(k + 1, 0);

    for (uint32_t old_u : node_set) {
        uint32_t new_u = remap[old_u];
        for (uint32_t idx = g.row_ptr[old_u]; idx < g.row_ptr[old_u + 1]; idx++) {
            if (node_set.count(g.col_idx[idx])) sub->row_ptr[new_u + 1]++;
        }
    }
    for (size_t i = 0; i < k; i++) sub->row_ptr[i + 1] += sub->row_ptr[i];

    sub->col_idx.resize(sub->row_ptr[k]);
    std::vector<uint32_t> pos(sub->row_ptr.begin(), sub->row_ptr.begin() + k);

    size_t edge_count = 0;
    for (uint32_t old_u : node_set) {
        uint32_t new_u = remap[old_u];
        for (uint32_t idx = g.row_ptr[old_u]; idx < g.row_ptr[old_u + 1]; idx++) {
            uint32_t old_v = g.col_idx[idx];
            if (node_set.count(old_v)) {
                uint32_t new_v = remap[old_v];
                sub->col_idx[pos[new_u]++] = new_v;
                if (new_u < new_v) edge_count++;
            }
        }
    }

    sub->num_edges = edge_count;
    return sub;
}

#endif  // RECCS_GRAPH_IO_H
