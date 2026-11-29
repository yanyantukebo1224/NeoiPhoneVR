#pragma once
#import "alvr_client_core.h"
#import "ShaderTypes.h"


// ABI adapter for Rust #[repr(C)] AlvrButtonValue (tag + 4-byte payload).
#include <stdint.h>
#include <stdbool.h>
typedef struct { int32_t tag; union { uint8_t binary; float scalar; } payload; } NeoiAlvrButtonValueABI;
typedef void (*NeoiAlvrSendButtonABI)(uint64_t, NeoiAlvrButtonValueABI);
static inline void neoi_alvr_send_button_binary(uint64_t path_id, bool pressed) {
    NeoiAlvrButtonValueABI value = {0}; value.tag = 0; value.payload.binary = pressed ? 1 : 0;
    ((NeoiAlvrSendButtonABI)alvr_send_button)(path_id, value);
}
static inline void neoi_alvr_send_button_scalar(uint64_t path_id, float scalar) {
    NeoiAlvrButtonValueABI value = {0}; value.tag = 1; value.payload.scalar = scalar;
    ((NeoiAlvrSendButtonABI)alvr_send_button)(path_id, value);
}
