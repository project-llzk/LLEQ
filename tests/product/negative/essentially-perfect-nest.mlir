// RUN: lleq dump-store --struct Nested %s | FileCheck %s

module attributes {llzk.lang} {
  struct.def @Nested {
    struct.member @out : !array.type<2 x !felt.type>
    function.def @product(%x: !felt.type) -> !struct.type<@Nested<[]>> {
      %self = struct.new : <@Nested<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 2 : index
      %step = arith.constant 1 : index
      %buf = array.new : <2 x !felt.type> {product_source = "compute"}
      %out = struct.readm %self[@out] : !struct.type<@Nested<[]>>, !array.type<2 x !felt.type> {product_source = "constrain"}
      scf.for %i = %lo to %hi step %step {
        // Both prefix values are used only to compute inner updates.
        %twice = felt.add %x, %x
        %term = felt.mul %twice, %x
        // The inner loop deliberately has no product_source attribute.
        %r:2 = scf.for %j = %lo to %hi step %step
            iter_args(%w = %x, %c = %x) -> (!felt.type, !felt.type) {
          %a = felt.add %w, %term
          %b = felt.sub %c, %term
          scf.yield %a, %b : !felt.type, !felt.type
        }
        array.write %buf[%i] = %r#0 : !array.type<2 x !felt.type>, !felt.type {product_source = "compute"}
        %v = array.read %out[%i] : !array.type<2 x !felt.type>, !felt.type {product_source = "constrain"}
        constrain.eq %v, %r#1 : !felt.type {product_source = "constrain"}
      } {product_source = "fused"}
      struct.writem %self[@out] = %buf : !struct.type<@Nested<[]>>, !array.type<2 x !felt.type> {product_source = "compute"}
      function.return %self : !struct.type<@Nested<[]>>
    }
  }
}

// Both results must reach the indexed output, even when the updates differ.
// CHECK-DAG: out_w[
// CHECK-DAG: out_c[
// CHECK: out: not equivalent
