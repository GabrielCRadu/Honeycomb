/*
 * ufsbench - random read benchmark for phone storage (UFS).
 *
 * Measures what the expert streamer and the Engram reader will see:
 * random reads of a fixed block size at a given queue depth.
 * Queue depth N is emulated with N threads, each doing blocking pread().
 *
 * Usage:
 *   ufsbench create <file> <size_mib>
 *   ufsbench read   <file> <block_kib> <threads> <seconds> [direct|buffered]
 *
 * "direct" (default) opens the file with O_DIRECT so the page cache is
 * bypassed. "buffered" uses normal reads after asking the kernel to drop
 * the file from the page cache (POSIX_FADV_DONTNEED). It is closer to what
 * mmap or pread without O_DIRECT gives, but only valid on the first pass.
 *
 * Output is one line of key=value pairs, easy to paste into bench/RESULTS.md.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define ALIGN 4096
#define MAX_THREADS 64
#define MAX_SAMPLES (1u << 22)

struct worker {
    pthread_t   tid;
    int         fd;
    size_t      block;
    uint64_t    nblocks;
    double      deadline;
    uint64_t    seed;
    uint64_t    nreads;
    uint64_t    nbytes;
    uint32_t   *lat_us;   /* per read latency in microseconds */
    uint32_t    nlat;
    int         err;
};

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

/* xorshift64*: cheap and good enough to spread offsets */
static uint64_t rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ull;
}

static void *worker_main(void *arg) {
    struct worker *w = (struct worker *) arg;
    void *buf = NULL;
    if (posix_memalign(&buf, ALIGN, w->block) != 0) {
        w->err = ENOMEM;
        return NULL;
    }
    while (1) {
        double t0 = now_s();
        if (t0 >= w->deadline) break;
        uint64_t blk = rng_next(&w->seed) % w->nblocks;
        off_t off = (off_t) (blk * w->block);
        size_t done = 0;
        while (done < w->block) {
            ssize_t r = pread(w->fd, (char *) buf + done, w->block - done, off + (off_t) done);
            if (r < 0) {
                if (errno == EINTR) continue;
                w->err = errno;
                free(buf);
                return NULL;
            }
            if (r == 0) break;
            done += (size_t) r;
        }
        double t1 = now_s();
        w->nreads++;
        w->nbytes += done;
        if (w->nlat < MAX_SAMPLES / MAX_THREADS) {
            w->lat_us[w->nlat++] = (uint32_t) ((t1 - t0) * 1e6);
        }
    }
    free(buf);
    return NULL;
}

static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *) a, y = *(const uint32_t *) b;
    return (x > y) - (x < y);
}

static int do_create(const char *path, uint64_t size_mib) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        fprintf(stderr, "open %s: %s\n", path, strerror(errno));
        return 1;
    }
    const size_t chunk = 4u << 20;
    char *buf = malloc(chunk);
    if (!buf) return 1;
    uint64_t seed = 0x9e3779b97f4a7c15ull;
    /* random content, so compression in the storage stack cannot help */
    for (size_t i = 0; i < chunk / 8; i++) ((uint64_t *) buf)[i] = rng_next(&seed);
    double t0 = now_s();
    for (uint64_t i = 0; i < size_mib / 4; i++) {
        ((uint64_t *) buf)[0] = i; /* make each chunk distinct */
        if (write(fd, buf, chunk) != (ssize_t) chunk) {
            fprintf(stderr, "write: %s\n", strerror(errno));
            close(fd);
            free(buf);
            return 1;
        }
    }
    fsync(fd);
    double t1 = now_s();
    close(fd);
    free(buf);
    printf("create file=%s size_mib=%" PRIu64 " seconds=%.2f write_mb_s=%.1f\n",
           path, size_mib, t1 - t0, (double) size_mib * 1.048576 / (t1 - t0));
    return 0;
}

static int do_read(const char *path, size_t block_kib, int nthreads, double seconds, int direct) {
    if (nthreads < 1 || nthreads > MAX_THREADS) {
        fprintf(stderr, "threads must be 1..%d\n", MAX_THREADS);
        return 1;
    }
    size_t block = block_kib * 1024;
    if (block < ALIGN || block % ALIGN) {
        fprintf(stderr, "block must be a multiple of 4 KiB\n");
        return 1;
    }
    int flags = O_RDONLY;
#ifdef O_DIRECT
    if (direct) flags |= O_DIRECT;
#endif
    struct stat st;
    if (stat(path, &st) != 0) {
        fprintf(stderr, "stat %s: %s\n", path, strerror(errno));
        return 1;
    }
    uint64_t nblocks = (uint64_t) st.st_size / block;
    if (nblocks < 16) {
        fprintf(stderr, "file too small for this block size\n");
        return 1;
    }
    if (!direct) {
        int fd = open(path, O_RDONLY);
        if (fd >= 0) {
            posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            close(fd);
        }
    }

    struct worker w[MAX_THREADS];
    memset(w, 0, sizeof(w));
    uint32_t *lat = calloc(MAX_SAMPLES, sizeof(uint32_t));
    if (!lat) return 1;
    double start = now_s();
    for (int i = 0; i < nthreads; i++) {
        w[i].fd = open(path, flags);
        if (w[i].fd < 0) {
            fprintf(stderr, "open %s: %s%s\n", path, strerror(errno),
                    direct ? " (try buffered: O_DIRECT may be unsupported)" : "");
            return 1;
        }
        if (!direct) posix_fadvise(w[i].fd, 0, 0, POSIX_FADV_RANDOM);
        w[i].block = block;
        w[i].nblocks = nblocks;
        w[i].deadline = start + seconds;
        w[i].seed = 0x1234567ull + (uint64_t) i * 0x9e3779b97f4a7c15ull;
        w[i].lat_us = lat + (size_t) i * (MAX_SAMPLES / MAX_THREADS);
        pthread_create(&w[i].tid, NULL, worker_main, &w[i]);
    }
    uint64_t nreads = 0, nbytes = 0;
    uint32_t nlat = 0;
    for (int i = 0; i < nthreads; i++) {
        pthread_join(w[i].tid, NULL);
        close(w[i].fd);
        if (w[i].err) {
            fprintf(stderr, "thread %d: %s\n", i, strerror(w[i].err));
            return 1;
        }
        nreads += w[i].nreads;
        nbytes += w[i].nbytes;
        /* compact the samples to the front */
        memmove(lat + nlat, w[i].lat_us, w[i].nlat * sizeof(uint32_t));
        nlat += w[i].nlat;
    }
    double elapsed = now_s() - start;
    qsort(lat, nlat, sizeof(uint32_t), cmp_u32);
    uint32_t p50 = nlat ? lat[nlat / 2] : 0;
    uint32_t p99 = nlat ? lat[(uint32_t) ((uint64_t) nlat * 99 / 100)] : 0;
    printf("read file_mib=%" PRIu64 " block_kib=%zu qd=%d mode=%s seconds=%.2f reads=%" PRIu64
           " mb_s=%.1f iops=%.0f lat_p50_us=%u lat_p99_us=%u\n",
           (uint64_t) st.st_size >> 20, block_kib, nthreads, direct ? "direct" : "buffered", elapsed,
           nreads, (double) nbytes / elapsed / 1e6, (double) nreads / elapsed, p50, p99);
    free(lat);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 4 && strcmp(argv[1], "create") == 0) {
        return do_create(argv[2], strtoull(argv[3], NULL, 10));
    }
    if (argc >= 6 && strcmp(argv[1], "read") == 0) {
        int direct = !(argc >= 7 && strcmp(argv[6], "buffered") == 0);
        return do_read(argv[2], strtoul(argv[3], NULL, 10), atoi(argv[4]), atof(argv[5]), direct);
    }
    fprintf(stderr,
            "usage:\n"
            "  %s create <file> <size_mib>\n"
            "  %s read   <file> <block_kib> <threads> <seconds> [direct|buffered]\n",
            argv[0], argv[0]);
    return 2;
}
