#ifndef ATELIER_BACKEND_ABI_H
#define ATELIER_BACKEND_ABI_H

#include <stdint.h>

#if defined(_WIN32)
#  define ATELIER_BACKEND_EXPORT __declspec(dllexport)
#else
#  define ATELIER_BACKEND_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/*
 * One DLL per native C++ inference backend. All strings are UTF-8 JSON.
 * ABI version 2 is intentionally small: model lifetime is explicit and every
 * output buffer is released with the exporting library's free function.
 */
#define ATELIER_BACKEND_ABI_VERSION 2u

typedef struct atelier_backend_handle atelier_backend_handle;

ATELIER_BACKEND_EXPORT uint32_t atelier_backend_abi_version(void);
ATELIER_BACKEND_EXPORT const char * atelier_backend_name(void);
ATELIER_BACKEND_EXPORT const char * atelier_backend_version(void);

/* Loads a model/runtime from a JSON config. Returns NULL on failure; details
 * are available through atelier_backend_last_error() on the same thread. */
ATELIER_BACKEND_EXPORT atelier_backend_handle * atelier_backend_create(
    const char * config_json);

/* Returns 0 when inference succeeded. The output JSON is always allocated on
 * normal return (success or handled failure) and must be freed by the caller. */
ATELIER_BACKEND_EXPORT int atelier_backend_infer(
    atelier_backend_handle * handle,
    const char * request_json,
    char ** result_json);

ATELIER_BACKEND_EXPORT void atelier_backend_destroy(
    atelier_backend_handle * handle);
ATELIER_BACKEND_EXPORT void atelier_backend_free(char * value);
ATELIER_BACKEND_EXPORT const char * atelier_backend_last_error(void);

/* Native parameter declarations and independent progress, stop, and stream
 * support. The caller frees the allocated JSON via atelier_backend_free. */
ATELIER_BACKEND_EXPORT int atelier_backend_contract(char ** result_json);

/* Optional ABI extension used only by model-plan discovery.
 * Return 0 and an allocated JSON metadata object with input/output names,
 * shapes and dtypes, or non-zero with an error object via result_json.
 * Callers must use atelier_backend_free on result_json. */
ATELIER_BACKEND_EXPORT int atelier_backend_describe_model(
    const char * model_path,
    char ** result_json);

/* Optional controls. Poll stop from native workers as needed. Emit runs on
 * the calling thread, synchronously, and its data is borrowed for the call.
 * kind: 1 = token-count progress, 2 = percentage, 3 = native stream bytes.
 * No callback or user pointer may be retained after infer returns. */
typedef struct atelier_infer_control {
    void * user;
    int (*stop)(void * user);
    void (*emit)(void * user, uint32_t kind, uint64_t completed, uint64_t total,
                 const uint8_t * data, uint64_t size);
} atelier_infer_control;

ATELIER_BACKEND_EXPORT int atelier_backend_infer_controlled(
    atelier_backend_handle * handle, const char * request_json, char ** result_json,
    const atelier_infer_control * control);

/* Optional live runtime device inventory. The caller frees result_json. */
ATELIER_BACKEND_EXPORT int atelier_backend_devices(char ** result_json);

#ifdef __cplusplus
}
#endif

#endif
