/*
 * Fast A* pathfinding on a 2D occupancy grid.
 *
 * Compile:  gcc -shared -O2 -fPIC -o fast_astar.so fast_astar.c -lm
 *
 * Grid layout: row-major int8_t[height * width], index = y * width + x.
 *   0 = free, >= 1 = occupied.
 */

#include <stdint.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>

/* ---------- binary min-heap (f_score, node_index) ---------- */

typedef struct {
    float f;
    int   idx;
} HeapNode;

typedef struct {
    HeapNode *data;
    int       size;
    int       cap;
} MinHeap;

static inline void heap_init(MinHeap *h, int cap) {
    h->data = (HeapNode *)malloc(sizeof(HeapNode) * (size_t)cap);
    h->size = 0;
    h->cap  = cap;
}

static inline void heap_free(MinHeap *h) {
    free(h->data);
    h->data = NULL;
    h->size = 0;
}

static inline void heap_push(MinHeap *h, float f, int idx) {
    int i = h->size++;
    h->data[i].f   = f;
    h->data[i].idx = idx;
    /* sift up */
    while (i > 0) {
        int p = (i - 1) >> 1;
        if (h->data[p].f <= h->data[i].f) break;
        HeapNode tmp = h->data[p];
        h->data[p] = h->data[i];
        h->data[i] = tmp;
        i = p;
    }
}

static inline HeapNode heap_pop(MinHeap *h) {
    HeapNode top = h->data[0];
    h->data[0] = h->data[--h->size];
    /* sift down */
    int i = 0;
    for (;;) {
        int l = 2 * i + 1;
        int r = l + 1;
        int smallest = i;
        if (l < h->size && h->data[l].f < h->data[smallest].f) smallest = l;
        if (r < h->size && h->data[r].f < h->data[smallest].f) smallest = r;
        if (smallest == i) break;
        HeapNode tmp = h->data[i];
        h->data[i] = h->data[smallest];
        h->data[smallest] = tmp;
        i = smallest;
    }
    return top;
}

/* ---------- A* core ---------- */

static const float DIAG = 1.41421356f;

/* 8-connected neighbor offsets and costs */
static const int DX[8] = { -1,  1,  0,  0, -1, -1,  1,  1 };
static const int DY[8] = {  0,  0, -1,  1, -1,  1, -1,  1 };
static const float COST[8] = { 1.f, 1.f, 1.f, 1.f, DIAG, DIAG, DIAG, DIAG };

/*
 * fast_astar
 *
 *   grid        - int8_t[height * width], 0=free, >=1=occupied
 *   width/height- grid dimensions
 *   sx, sy      - start (grid coords)
 *   gx, gy      - goal  (grid coords)
 *   path_out    - caller-allocated buffer, filled with [x0,y0, x1,y1, ...]
 *   max_pts     - capacity of path_out in POINTS (each point = 2 ints)
 *   length_out  - (output) path length in grid-cell units
 *
 * Returns: number of points in path, 0 if no path, -1 on error.
 */
int fast_astar(const int8_t *grid, int width, int height,
               int sx, int sy, int gx, int gy,
               int *path_out, int max_pts, float *length_out)
{
    if (!grid || !path_out || !length_out) return -1;
    if (sx < 0 || sx >= width || sy < 0 || sy >= height) return 0;
    if (gx < 0 || gx >= width || gy < 0 || gy >= height) return 0;
    if (grid[sy * width + sx] >= 1) return 0;
    if (grid[gy * width + gx] >= 1) return 0;
    if (sx == gx && sy == gy) {
        path_out[0] = sx;
        path_out[1] = sy;
        *length_out = 0.f;
        return 1;
    }

    int n = width * height;

    /* g_score: init to +inf */
    float *g_score = (float *)malloc(sizeof(float) * (size_t)n);
    if (!g_score) return -1;
    for (int i = 0; i < n; i++) g_score[i] = 1e30f;

    /* came_from: store parent index, -1 = none */
    int *came_from = (int *)malloc(sizeof(int) * (size_t)n);
    if (!came_from) { free(g_score); return -1; }
    memset(came_from, 0xff, sizeof(int) * (size_t)n);  /* fill with -1 */

    /* closed set */
    uint8_t *closed = (uint8_t *)calloc((size_t)n, 1);
    if (!closed) { free(g_score); free(came_from); return -1; }

    /* open set */
    MinHeap heap;
    heap_init(&heap, n);
    if (!heap.data) { free(g_score); free(came_from); free(closed); return -1; }

    int start_idx = sy * width + sx;
    int goal_idx  = gy * width + gx;

    g_score[start_idx] = 0.f;
    float h0 = sqrtf((float)((gx - sx) * (gx - sx) + (gy - sy) * (gy - sy)));
    heap_push(&heap, h0, start_idx);

    int found = 0;

    while (heap.size > 0) {
        HeapNode cur = heap_pop(&heap);
        int ci = cur.idx;
        if (ci == goal_idx) { found = 1; break; }
        if (closed[ci]) continue;
        closed[ci] = 1;

        int cx = ci % width;
        int cy = ci / width;

        for (int d = 0; d < 8; d++) {
            int nx = cx + DX[d];
            int ny = cy + DY[d];
            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
            int ni = ny * width + nx;
            if (grid[ni] >= 1) continue;
            if (closed[ni]) continue;

            float ng = g_score[ci] + COST[d];
            if (ng < g_score[ni]) {
                g_score[ni] = ng;
                came_from[ni] = ci;
                float h = sqrtf((float)((gx - nx) * (gx - nx) + (gy - ny) * (gy - ny)));
                heap_push(&heap, ng + h, ni);
            }
        }
    }

    int count = 0;
    if (found) {
        /* trace back to find path length */
        int path_len = 0;
        for (int p = goal_idx; p != -1; p = came_from[p]) path_len++;

        /* fill path buffer (reverse order: goal -> start) */
        int pts = path_len;
        if (pts > max_pts) pts = max_pts;
        int p = goal_idx;
        for (int i = 0; i < pts; i++) {
            path_out[i * 2]     = p % width;
            path_out[i * 2 + 1] = p / width;
            p = came_from[p];
        }
        /* reverse in-place to get start -> goal */
        for (int i = 0; i < pts / 2; i++) {
            int j = pts - 1 - i;
            int tx = path_out[i * 2], ty = path_out[i * 2 + 1];
            path_out[i * 2]     = path_out[j * 2];
            path_out[i * 2 + 1] = path_out[j * 2 + 1];
            path_out[j * 2]     = tx;
            path_out[j * 2 + 1] = ty;
        }
        *length_out = g_score[goal_idx];
        count = pts;
    }

    free(g_score);
    free(came_from);
    free(closed);
    heap_free(&heap);
    return count;
}
