#include "affine.h"
#include "arch.h"
#include "registry.h"

#include <hwy/base.h>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "affine.cpp"
#include <hwy/foreach_target.h>

#include <hwy/highway.h>
#include "affine-inl.h"

#if HWY_ONCE

#include "registry-inl.h"

namespace chepp::nnue {

void register_affine_kernels(KernelRegistry& registry) noexcept {
    using Op  = AffineOperation;
    using Col = AffineSimdColMaj;
    using Row = AffineSimdRowMaj;
    using Sp  = AffineSimdSparse;

    // First config is the default before tuning.
    registry.register_kernels<arch::Aff0,
                              Col{4, Op::SumOfMulQuadAdd},
                              scalar_config,
                              Row{1, Op::SumOfMulQuadAdd},
                              Row{2, Op::SumOfMulQuadAdd},
                              Row{4, Op::SumOfMulQuadAdd},
                              Row{8, Op::SumOfMulQuadAdd},
                              Row{1, Op::MulPairwiseAdd},
                              Row{2, Op::MulPairwiseAdd},
                              Row{4, Op::MulPairwiseAdd},
                              Row{8, Op::MulPairwiseAdd},
                              Col{1, Op::SumOfMulQuadAdd},
                              Col{2, Op::SumOfMulQuadAdd},
                              Col{8, Op::SumOfMulQuadAdd},
                              Col{1, Op::MulPairwiseAdd},
                              Col{2, Op::MulPairwiseAdd},
                              Col{4, Op::MulPairwiseAdd},
                              Col{8, Op::MulPairwiseAdd},
                              Sp{1, Op::SumOfMulQuadAdd},
                              Sp{2, Op::SumOfMulQuadAdd},
                              Sp{4, Op::SumOfMulQuadAdd},
                              Sp{1, Op::MulPairwiseAdd},
                              Sp{2, Op::MulPairwiseAdd},
                              Sp{4, Op::MulPairwiseAdd}>();

    registry.register_kernels<arch::Aff1,
                              Col{2, Op::SumOfMulQuadAdd},
                              scalar_config,
                              Col{1, Op::SumOfMulQuadAdd},
                              Col{4, Op::SumOfMulQuadAdd},
                              Col{1, Op::MulPairwiseAdd},
                              Col{2, Op::MulPairwiseAdd},
                              Col{4, Op::MulPairwiseAdd},
                              Row{1, Op::SumOfMulQuadAdd},
                              Row{2, Op::SumOfMulQuadAdd}>();

    registry.register_kernels<arch::Aff2,
                              Row{1, Op::SumOfMulQuadAdd},
                              scalar_config,
                              Row{1, Op::MulPairwiseAdd},
                              Col{1, Op::SumOfMulQuadAdd}>();
}

} // namespace chepp::nnue

#endif // HWY_ONCE
