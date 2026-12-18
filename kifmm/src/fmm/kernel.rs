use green_kernels::{helmholtz_3d::Helmholtz3dKernel, laplace_3d::Laplace3dKernel};
use rlst::RlstScalar;

use crate::modified_helmholtz::ModifiedHelmholtz3dComplexKernel;
use crate::traits::fmm::HomogenousKernel;

#[cfg(feature = "mpi")]
pub(crate) trait HelmholtzFamily:
    green_kernels::traits::Kernel + HomogenousKernel + Default + Clone + Send + Sync
{
}

#[cfg(feature = "mpi")]
impl<T: RlstScalar<Complex = T>> HelmholtzFamily for Helmholtz3dKernel<T> where
    Self: green_kernels::traits::Kernel<T = T> + Default + Clone + Send + Sync
{
}

#[cfg(feature = "mpi")]
impl<T: RlstScalar<Complex = T>> HelmholtzFamily for ModifiedHelmholtz3dComplexKernel<T>
where
    Self: green_kernels::traits::Kernel<T = T> + Default + Clone + Send + Sync,
    T: Send + Sync,
    T::Real: Send + Sync,
{
}

impl<T> HomogenousKernel for Laplace3dKernel<T>
where
    T: RlstScalar,
{
    fn is_homogenous(&self) -> bool {
        true
    }
}

impl<T> HomogenousKernel for Helmholtz3dKernel<T>
where
    T: RlstScalar<Complex = T>,
{
    fn is_homogenous(&self) -> bool {
        false
    }
}

impl<T> HomogenousKernel for ModifiedHelmholtz3dComplexKernel<T>
where
    T: RlstScalar<Complex = T> + Send + Sync,
    T::Real: Send + Sync,
{
    fn is_homogenous(&self) -> bool {
        false
    }
}
