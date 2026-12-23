#pragma once
// Shared C ABI implemented identically by libcutea_cuda.so (GPU) and libcutea_cpu.so (CPU).

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CuteaHandle CuteaHandle;

// Returns number of available devices (GPU count for CUDA backend, CPU thread count for CPU backend).
int cutea_device_count(void);

// Create persistent converter handle (loads weights once into VRAM or mmap'd RAM).
// device_spec: CUDA GPU spec ("0", "all", "0,1,..."); ignored by CPU backend.
// budget: packed token budget per batch (0 = auto).
// num_threads: CPU OpenMP thread count (0 = auto); ignored by CUDA backend.
// autotune: 1 to empirically autotune cuBLASLt algorithms (CUDA only), 0 to skip.
CuteaHandle* cutea_create(const char* weights_path,
                          const char* device_spec,
                          int budget,
                          int num_threads,
                          int autotune,
                          char* err_buf,
                          int err_buf_len);

// Write a short human-readable description of the active backend into buf.
void cutea_backend_info(const CuteaHandle* h, char* buf, int buf_len);

// Convert an in-memory batch of amino-acid sequences (uppercase/lowercase ASCII).
// out_buf: caller-allocated buffer of at least sum(lens) bytes (receives ASCII TEA letters).
// out_th, out_tl: optional arrays of length n_seqs (pass NULL to skip confidence calculation).
// Returns 0 on success, non-zero on error.
int cutea_convert_batch(CuteaHandle* h,
                        int n_seqs,
                        const char* const* seqs,
                        const int* lens,
                        char* out_buf,
                        double* out_th,
                        double* out_tl,
                        char* err_buf,
                        int err_buf_len);

// Convert a FASTA file to a TEA FASTA file (atomic .partial -> rename).
// Returns 0 on success, non-zero on error.
int cutea_convert_fasta(CuteaHandle* h,
                        const char* fasta_path,
                        const char* output_path,
                        int confidence_headers,
                        int overwrite,
                        int* out_n_seqs,
                        long long* out_n_residues,
                        double* out_seconds,
                        char* err_buf,
                        int err_buf_len);

// Destroy converter handle and free resources.
void cutea_destroy(CuteaHandle* h);

#ifdef __cplusplus
}
#endif
