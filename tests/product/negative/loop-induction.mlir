// RUN: lleq dump-store --struct Empty %s | FileCheck %s --check-prefix=EMPTY
// RUN: lleq dump-store --struct Indices %s | FileCheck %s --check-prefix=INDICES
// RUN: lleq dump-store --struct Split %s | FileCheck %s --check-prefix=SPLIT
// RUN: lleq dump-store --struct Predicates %s | FileCheck %s --check-prefix=PREDICATES

module attributes {llzk.lang} {
  // A common yield cannot overwrite different initial values on zero trips.
  struct.def @Empty {
    struct.member @out : !felt.type
    function.def @product(%x: !felt.type, %y: !felt.type) -> !struct.type<@Empty<[]>> {
      %self = struct.new : <@Empty<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 0 : index
      %step = arith.constant 1 : index
      %r:2 = scf.for %i = %lo to %hi step %step
          iter_args(%w = %x, %c = %y) -> (!felt.type, !felt.type) {
        scf.yield %x, %x : !felt.type, !felt.type
      }
      struct.writem %self[@out] = %r#0 : !struct.type<@Empty<[]>>, !felt.type {product_source = "compute"}
      %out = struct.readm %self[@out] : !struct.type<@Empty<[]>>, !felt.type {product_source = "constrain"}
      constrain.eq %out, %r#1 : !felt.type {product_source = "constrain"}
      function.return %self : !struct.type<@Empty<[]>>
    }
  }
  // EMPTY-DAG: out_w:
  // EMPTY-DAG: out_c:
  // EMPTY: out: not equivalent

  // The second accumulator reads slot zero on every iteration.
  struct.def @Indices {
    struct.member @out : !felt.type
    function.def @product(%vals: !array.type<2 x !felt.type>) -> !struct.type<@Indices<[]>> {
      %self = struct.new : <@Indices<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 2 : index
      %step = arith.constant 1 : index
      %zero = felt.const 0
      %r:2 = scf.for %i = %lo to %hi step %step
          iter_args(%w = %zero, %c = %zero) -> (!felt.type, !felt.type) {
        %val = array.read %vals[%i] : !array.type<2 x !felt.type>, !felt.type
        %a = felt.add %w, %val
        %first = array.read %vals[%lo] : !array.type<2 x !felt.type>, !felt.type
        %b = felt.add %c, %first
        scf.yield %a, %b : !felt.type, !felt.type
      }
      struct.writem %self[@out] = %r#0 : !struct.type<@Indices<[]>>, !felt.type {product_source = "compute"}
      %out = struct.readm %self[@out] : !struct.type<@Indices<[]>>, !felt.type {product_source = "constrain"}
      constrain.eq %out, %r#1 : !felt.type {product_source = "constrain"}
      function.return %self : !struct.type<@Indices<[]>>
    }
  }
  // INDICES-DAG: out_w:
  // INDICES-DAG: out_c:
  // INDICES: out: not equivalent

  // The equal starts split into two independent pairs with different updates.
  struct.def @Split {
    struct.member @out : !felt.type
    function.def @product(%x: !felt.type) -> !struct.type<@Split<[]>> {
      %self = struct.new : <@Split<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 2 : index
      %step = arith.constant 1 : index
      %r:4 = scf.for %i = %lo to %hi step %step
          iter_args(%a = %x, %b = %x, %c = %x, %d = %x)
          -> (!felt.type, !felt.type, !felt.type, !felt.type) {
        %p = felt.add %a, %x
        %q = felt.sub %b, %x
        %s = felt.add %c, %x
        %t = felt.sub %d, %x
        scf.yield %p, %q, %s, %t : !felt.type, !felt.type, !felt.type, !felt.type
      }
      %w = felt.mul %r#0, %r#2
      %c = felt.mul %r#1, %r#3
      struct.writem %self[@out] = %w : !struct.type<@Split<[]>>, !felt.type {product_source = "compute"}
      %out = struct.readm %self[@out] : !struct.type<@Split<[]>>, !felt.type {product_source = "constrain"}
      constrain.eq %out, %c : !felt.type {product_source = "constrain"}
      function.return %self : !struct.type<@Split<[]>>
    }
  }
  // SPLIT-DAG: out_w:
  // SPLIT-DAG: out_c:
  // SPLIT: out: not equivalent

  // The generic symbolic fallback omits comparison predicates.
  struct.def @Predicates {
    struct.member @out : !felt.type
    function.def @product(%x: !felt.type) -> !struct.type<@Predicates<[]>> {
      %self = struct.new : <@Predicates<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 2 : index
      %step = arith.constant 1 : index
      %r:2 = scf.for %i = %lo to %hi step %step
          iter_args(%w = %x, %c = %x) -> (!felt.type, !felt.type) {
        %p = arith.cmpi eq, %i, %lo : index
        %q = arith.cmpi ne, %i, %lo : index
        %a = felt.add %w, %x
        %b = felt.add %c, %x
        %u = arith.select %p, %a, %x : !felt.type
        %v = arith.select %q, %b, %x : !felt.type
        scf.yield %u, %v : !felt.type, !felt.type
      }
      struct.writem %self[@out] = %r#0 : !struct.type<@Predicates<[]>>, !felt.type {product_source = "compute"}
      %out = struct.readm %self[@out] : !struct.type<@Predicates<[]>>, !felt.type {product_source = "constrain"}
      constrain.eq %out, %r#1 : !felt.type {product_source = "constrain"}
      function.return %self : !struct.type<@Predicates<[]>>
    }
  }
  // PREDICATES-DAG: out_w:
  // PREDICATES-DAG: out_c:
  // PREDICATES: out: not equivalent
}
