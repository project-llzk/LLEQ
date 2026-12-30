// RUN: lleq dump-store --struct FusedReduce %s | FileCheck %s --check-prefix=FUSEDREDUCE
// RUN: lleq dump-store --struct CommonYield %s | FileCheck %s --check-prefix=COMMONYIELD
// RUN: lleq dump-store --struct Mutual %s | FileCheck %s --check-prefix=MUTUAL
// RUN: lleq dump-store --struct Counters %s | FileCheck %s --check-prefix=COUNTERS

module attributes {llzk.lang} {
  // The reduction in reduce.llzk with both accumulators in one loop.
  poly.template @ReduceTemplate {
    poly.param @N : index
    struct.def @FusedReduce {
      struct.member @out : !felt.type
      function.def @product(%vals: !array.type<@N x !felt.type>) -> !struct.type<@ReduceTemplate::@FusedReduce<[@N]>> {
        %self = struct.new : <@ReduceTemplate::@FusedReduce<[@N]>>
        %lo = arith.constant 0 : index
        %hi = poly.read_const @N : index
        %step = arith.constant 1 : index
        %zero = felt.const 0
        %r:2 = scf.for %i = %lo to %hi step %step
            iter_args(%w = %zero, %c = %zero) -> (!felt.type, !felt.type) {
          %val = array.read %vals[%i] : !array.type<@N x !felt.type>, !felt.type
          %a = felt.add %w, %val
          %b = felt.add %c, %val
          scf.yield %a, %b : !felt.type, !felt.type
        }
        struct.writem %self[@out] = %r#0 : !struct.type<@ReduceTemplate::@FusedReduce<[@N]>>, !felt.type {product_source = "compute"}
        %out = struct.readm %self[@out] : !struct.type<@ReduceTemplate::@FusedReduce<[@N]>>, !felt.type {product_source = "constrain"}
        constrain.eq %out, %r#1 : !felt.type {product_source = "constrain"}
        function.return %self : !struct.type<@ReduceTemplate::@FusedReduce<[@N]>>
      }
    }
  }
  // FUSEDREDUCE-DAG: out_w:
  // FUSEDREDUCE-DAG: out_c:
  // FUSEDREDUCE: out: equivalent

  // Unequal starts are overwritten by a common yield on the first trip.
  struct.def @CommonYield {
    struct.member @out : !felt.type
    function.def @product(%x: !felt.type, %y: !felt.type) -> !struct.type<@CommonYield<[]>> {
      %self = struct.new : <@CommonYield<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 2 : index
      %step = arith.constant 1 : index
      %r:2 = scf.for %i = %lo to %hi step %step
          iter_args(%w = %x, %c = %y) -> (!felt.type, !felt.type) {
        scf.yield %x, %x : !felt.type, !felt.type
      }
      struct.writem %self[@out] = %r#0 : !struct.type<@CommonYield<[]>>, !felt.type {product_source = "compute"}
      %out = struct.readm %self[@out] : !struct.type<@CommonYield<[]>>, !felt.type {product_source = "constrain"}
      constrain.eq %out, %r#1 : !felt.type {product_source = "constrain"}
      function.return %self : !struct.type<@CommonYield<[]>>
    }
  }
  // COMMONYIELD-DAG: out_w:
  // COMMONYIELD-DAG: out_c:
  // COMMONYIELD: out: equivalent

  // Each pair needs the other pair to stay equal.
  struct.def @Mutual {
    struct.member @out : !felt.type
    function.def @product(%x: !felt.type, %y: !felt.type) -> !struct.type<@Mutual<[]>> {
      %self = struct.new : <@Mutual<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 2 : index
      %step = arith.constant 1 : index
      %r:4 = scf.for %i = %lo to %hi step %step
          iter_args(%a = %x, %b = %y, %c = %x, %d = %y)
          -> (!felt.type, !felt.type, !felt.type, !felt.type) {
        %aw = felt.add %a, %b
        %bw = felt.mul %a, %b
        %ac = felt.add %c, %d
        %bc = felt.mul %c, %d
        scf.yield %aw, %bw, %ac, %bc : !felt.type, !felt.type, !felt.type, !felt.type
      }
      %w = felt.sub %r#0, %r#1
      %c = felt.sub %r#2, %r#3
      struct.writem %self[@out] = %w : !struct.type<@Mutual<[]>>, !felt.type {product_source = "compute"}
      %out = struct.readm %self[@out] : !struct.type<@Mutual<[]>>, !felt.type {product_source = "constrain"}
      constrain.eq %out, %c : !felt.type {product_source = "constrain"}
      function.return %self : !struct.type<@Mutual<[]>>
    }
  }
  // MUTUAL-DAG: out_w:
  // MUTUAL-DAG: out_c:
  // MUTUAL: out: equivalent

  // Both integer and index equalities must survive conversion to field values.
  struct.def @Counters {
    struct.member @out : !felt.type
    function.def @product(%y: index) -> !struct.type<@Counters<[]>> {
      %self = struct.new : <@Counters<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 2 : index
      %step = arith.constant 1 : index
      %x = arith.index_cast %y : index to i32
      %one = arith.constant 1 : i32
      %r:4 = scf.for %i = %lo to %hi step %step
          iter_args(%a = %x, %b = %y, %c = %x, %d = %y) -> (i32, index, i32, index) {
        %aw = arith.addi %a, %one : i32
        %bw = arith.addi %b, %step : index
        %ac = arith.addi %c, %one : i32
        %bc = arith.addi %d, %step : index
        scf.yield %aw, %bw, %ac, %bc : i32, index, i32, index
      }
      %left = arith.index_cast %r#0 : i32 to index
      %iw = cast.tofelt %left : index, !felt.type
      %jw = cast.tofelt %r#1 : index, !felt.type
      %right = arith.index_cast %r#2 : i32 to index
      %ic = cast.tofelt %right : index, !felt.type
      %jc = cast.tofelt %r#3 : index, !felt.type
      %w = felt.add %iw, %jw
      %c = felt.add %ic, %jc
      struct.writem %self[@out] = %w : !struct.type<@Counters<[]>>, !felt.type {product_source = "compute"}
      %out = struct.readm %self[@out] : !struct.type<@Counters<[]>>, !felt.type {product_source = "constrain"}
      constrain.eq %out, %c : !felt.type {product_source = "constrain"}
      function.return %self : !struct.type<@Counters<[]>>
    }
  }
  // COUNTERS-DAG: out_w:
  // COUNTERS-DAG: out_c:
  // COUNTERS: out: equivalent
}
