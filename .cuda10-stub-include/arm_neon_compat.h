#pragma once
#include <arm_neon.h>
static __inline__ __attribute__((__always_inline__)) int8x16x4_t vld1q_s8_x4(const int8_t *p) { int8x16x4_t r; r.val[0]=vld1q_s8(p); r.val[1]=vld1q_s8(p+16); r.val[2]=vld1q_s8(p+32); r.val[3]=vld1q_s8(p+48); return r; }
static __inline__ __attribute__((__always_inline__)) uint8x16x4_t vld1q_u8_x4(const uint8_t *p) { uint8x16x4_t r; r.val[0]=vld1q_u8(p); r.val[1]=vld1q_u8(p+16); r.val[2]=vld1q_u8(p+32); r.val[3]=vld1q_u8(p+48); return r; }
static __inline__ __attribute__((__always_inline__)) int16x8x2_t vld1q_s16_x2(const int16_t *p) { int16x8x2_t r; r.val[0]=vld1q_s16(p); r.val[1]=vld1q_s16(p+8); return r; }
static __inline__ __attribute__((__always_inline__)) uint8x16x2_t vld1q_u8_x2(const uint8_t *p) { uint8x16x2_t r; r.val[0]=vld1q_u8(p); r.val[1]=vld1q_u8(p+16); return r; }
static __inline__ __attribute__((__always_inline__)) int8x16x2_t vld1q_s8_x2(const int8_t *p) { int8x16x2_t r; r.val[0]=vld1q_s8(p); r.val[1]=vld1q_s8(p+16); return r; }
