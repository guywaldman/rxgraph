/* Native igraph comparison for petgraph_memory.rs. Measure peak RSS externally. */
#include <igraph/igraph.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { uint64_t id, src, dest; } edge_t;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s NODE_COUNT build|search\n", argv[0]); return 2; }
    const size_t n = strtoull(argv[1], NULL, 10);
    const int search = strcmp(argv[2], "search") == 0;
    if (!n || (!search && strcmp(argv[2], "build") != 0)) return 2;
    const size_t offsets[] = {1, 7, 97, 997};
    size_t m = 0;
    for (size_t i = 0; i < 4; ++i) if (n > offsets[i]) m += n - offsets[i];
    edge_t *edges = malloc((m ? m : 1) * sizeof(*edges));
    if (!edges) return 2;
    size_t e = 0;
    for (size_t src = 0; src < n; ++src) {
        for (size_t i = 0; i < 4; ++i) if (src + offsets[i] < n) {
            edges[e] = (edge_t){ e, src, src + offsets[i] }; ++e;
        }
    }
    double start = now();
    igraph_vector_int_t endpoints;
    if (igraph_vector_int_init(&endpoints, (igraph_integer_t)(2*m))) return 2;
    for (size_t i = 0; i < m; ++i) {
        VECTOR(endpoints)[2*i] = (igraph_integer_t)edges[i].src;
        VECTOR(endpoints)[2*i+1] = (igraph_integer_t)edges[i].dest;
    }
    igraph_t graph;
    if (igraph_create(&graph, &endpoints, (igraph_integer_t)n, IGRAPH_DIRECTED)) return 2;
    igraph_vector_int_destroy(&endpoints);
    double build = now() - start;
    double elapsed = 0;
    size_t count = (size_t)igraph_vcount(&graph);
    if (search) {
        igraph_vector_int_t order;
        if (igraph_vector_int_init(&order, 0)) return 2;
        start = now();
        if (igraph_bfs_simple(&graph, 0, IGRAPH_OUT, &order, NULL, NULL)) return 2;
        elapsed = now() - start;
        count = (size_t)igraph_vector_int_size(&order);
        igraph_vector_int_destroy(&order);
    }
    if (count != n || (size_t)igraph_ecount(&graph) != m) return 2;
    printf("{\"library\":\"igraph\",\"operation\":\"%s\",\"nodes\":%zu,\"edges\":%zu,\"build_seconds\":%.9f,\"search_seconds\":%.9f,\"result_count\":%zu}\n", argv[2], n, m, build, elapsed, count);
    igraph_destroy(&graph);
    free(edges);
    return 0;
}
