use std::borrow::Cow;
use std::fs::create_dir_all;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::fmt::Debug;
use std::any::Any;

use bitvec::prelude::BitSlice;
use common::types::PointOffsetType;
use memory::madvise::AdviceSetting;

use crate::common::operation_error::{check_process_stopped, OperationResult};
use crate::common::Flusher;
use crate::data_types::named_vectors::CowVector;
use crate::data_types::primitive::PrimitiveVectorElement;
use crate::data_types::vectors::{VectorElementType, VectorRef};
use crate::types::{Distance, VectorStorageDatatype};
use crate::vector_storage::chunked_mmap_vectors::ChunkedMmapVectors;
use crate::vector_storage::chunked_vector_storage::{ChunkedVectorStorage, VectorOffsetType};
use crate::vector_storage::common::VECTOR_READ_BATCH_SIZE;
use crate::vector_storage::dense::dynamic_mmap_flags::DynamicMmapFlags;
use crate::vector_storage::in_ram_persisted_vectors::InRamPersistedVectors;
use crate::vector_storage::{DenseVectorStorage, VectorStorage, VectorStorageEnum};

const VECTORS_DIR_PATH: &str = "vectors";
const DELETED_DIR_PATH: &str = "deleted";

#[derive(Debug)]
pub struct AppendableMmapDenseVectorStorage<T: PrimitiveVectorElement, S: ChunkedVectorStorage<T>> {
    vectors: S,
    deleted: DynamicMmapFlags,
    distance: Distance,
    deleted_count: usize,
    _phantom: std::marker::PhantomData<T>,
}

impl<T: PrimitiveVectorElement, S: ChunkedVectorStorage<T>> AppendableMmapDenseVectorStorage<T, S> {
    /// Set deleted flag for given key. Returns previous deleted state.
    #[inline]
    fn set_deleted(&mut self, key: PointOffsetType, deleted: bool) -> OperationResult<bool> {
        if !deleted && self.vectors.len() <= key as usize {
            return Ok(false);
        }

        if self.deleted.len() <= key as usize {
            self.deleted.set_len(key as usize + 1)?;
        }
        let previous = self.deleted.set(key, deleted);
        if !previous && deleted {
            self.deleted_count += 1;
        } else if previous && !deleted {
            self.deleted_count -= 1;
        }
        Ok(previous)
    }
}

impl<T: PrimitiveVectorElement + std::fmt::Debug, S: ChunkedVectorStorage<T>> DenseVectorStorage<T>
    for AppendableMmapDenseVectorStorage<T, S>
{
    fn vector_dim(&self) -> usize {
        self.vectors.dim()
    }

    fn get_dense(&self, key: PointOffsetType) -> &[T] {
		// self.vectors
		// .get(key as VectorOffsetType)
		// .expect("mmap vector not found")
        let vector = self.vectors
        .get(key as VectorOffsetType)
        .expect("mmap vector not found");
        eprintln!("key: { }, vector: {:?}, thread id: {:?}", key, vector.as_ptr(), std::thread::current().id());
        vector
    }

    fn get_dense_batch<'a>(&'a self, keys: &[PointOffsetType], vectors: &mut [&'a [T]]) {
        debug_assert!(keys.len() == vectors.len());
        debug_assert!(keys.len() <= VECTOR_READ_BATCH_SIZE);

        let mut vector_offsets = [0; VECTOR_READ_BATCH_SIZE];
        for (i, key) in keys.iter().enumerate() {
            vector_offsets[i] = *key as VectorOffsetType;
        }
        self.vectors
            .get_batch(&vector_offsets[..keys.len()], vectors);
    }
}

impl<T: PrimitiveVectorElement + Debug, S: ChunkedVectorStorage<T>> VectorStorage
    for AppendableMmapDenseVectorStorage<T, S>
{
    fn distance(&self) -> Distance {
        self.distance
    }

    fn datatype(&self) -> VectorStorageDatatype {
        T::datatype()
    }

    fn is_on_disk(&self) -> bool {
        self.vectors.is_on_disk()
    }

    fn total_vector_count(&self) -> usize {
        self.vectors.len()
    }

    fn get_vector(&self, key: PointOffsetType) -> CowVector {
        self.get_vector_opt(key).expect("vector not found")
    }

    fn get_vector_opt(&self, key: PointOffsetType) -> Option<CowVector> {
        self.vectors
            .get(key as VectorOffsetType)
            .map(|slice| CowVector::from(T::slice_to_float_cow(slice.into())))
    }

    fn insert_vector(&mut self, key: PointOffsetType, vector: VectorRef) -> OperationResult<()> {
        let vector: &[VectorElementType] = vector.try_into()?;
        let vector = T::slice_from_float_cow(Cow::from(vector));
        self.vectors
            .insert(key as VectorOffsetType, vector.as_ref())?;
        self.set_deleted(key, false)?;
        Ok(())
    }

    fn update_from<'a>(
        &mut self,
        other_ids: &'a mut impl Iterator<Item = (CowVector<'a>, bool)>,
        stopped: &AtomicBool,
    ) -> OperationResult<Range<PointOffsetType>> {
        let start_index = self.vectors.len() as PointOffsetType;
        for (other_vector, other_deleted) in other_ids {
            check_process_stopped(stopped)?;
            // Do not perform preprocessing - vectors should be already processed
            let other_vector = T::slice_from_float_cow(Cow::try_from(other_vector)?);
            let new_id = self.vectors.push(other_vector.as_ref())?;
            self.set_deleted(new_id as PointOffsetType, other_deleted)?;
        }
        let end_index = self.vectors.len() as PointOffsetType;
        Ok(start_index..end_index)
    }

    fn flusher(&self) -> Flusher {
        Box::new({
            let vectors_flusher = self.vectors.flusher();
            let deleted_flusher = self.deleted.flusher();
            move || {
                vectors_flusher()?;
                deleted_flusher()?;
                Ok(())
            }
        })
    }

    fn files(&self) -> Vec<PathBuf> {
        let mut files = self.vectors.files();
        files.extend(self.deleted.files());
        files
    }

    fn delete_vector(&mut self, key: PointOffsetType) -> OperationResult<bool> {
        self.set_deleted(key, true)
    }

    fn is_deleted_vector(&self, key: PointOffsetType) -> bool {
        self.deleted.get(key)
    }

    fn deleted_vector_count(&self) -> usize {
        self.deleted_count
    }

    fn deleted_vector_bitslice(&self) -> &BitSlice {
        self.deleted.get_bitslice()
    }
    //function for swap_vectors
    fn swap_vectors(
		&mut self,
		a: PointOffsetType,
		b: PointOffsetType,
	) -> OperationResult<()> {
		if a == b {
			// println!("🟡 swap_vectors: a == b ({a}), skipping.");
			return Ok(());
		}

		// 1. 벡터 읽기
		let vec_a = self.vectors.get(a as VectorOffsetType).expect("vector A not found");
		let vec_b = self.vectors.get(b as VectorOffsetType).expect("vector B not found");

		// 2. 디버깅 출력: 스왑 전
		// println!("🔁 swap_vectors: a = {}, b = {}", a, b);
		// println!("📦 Before swap:");
		// println!(
		// 	"   ↪ vector[{}] = {:?}, addr = {:p}",
		// 	a,
		// 	&vec_a[..vec_a.len().min(5)],
		// 	vec_a.as_ptr()
		// );
		// println!(
		// 	"   ↪ vector[{}] = {:?}, addr = {:p}",
		// 	b,
		// 	&vec_b[..vec_b.len().min(5)],
		// 	vec_b.as_ptr()
		// );
		
		// 3. 벡터 복사 & 삽입
		let buf_a = vec_a.to_vec();
		let buf_b = vec_b.to_vec();
		self.vectors.insert(a as VectorOffsetType, &buf_b)?;
		self.vectors.insert(b as VectorOffsetType, &buf_a)?;

		// 4. 디버깅 출력: 스왑 후
		// let new_a = self.vectors.get(a as VectorOffsetType).expect("vector A missing post-swap");
		// let new_b = self.vectors.get(b as VectorOffsetType).expect("vector B missing post-swap");

		// println!("📦 After swap:");
		// println!(
		// 	"   ↪ vector[{}] = {:?}, addr = {:p}",
		// 	a,
		// 	&new_a[..new_a.len().min(5)],
		// 	new_a.as_ptr()
		// );
		// println!(
		// 	"   ↪ vector[{}] = {:?}, addr = {:p}",
		// 	b,
		// 	&new_b[..new_b.len().min(5)],
		// 	new_b.as_ptr()
		// );

		// println!("✅ swap_vectors completed.\n\n");

		Ok(())
	}
}

pub fn open_appendable_memmap_vector_storage(
    path: &Path,
    dim: usize,
    distance: Distance,
) -> OperationResult<VectorStorageEnum> {
    let storage =
        open_appendable_memmap_vector_storage_impl::<VectorElementType>(path, dim, distance)?;

    Ok(VectorStorageEnum::DenseAppendableMemmap(Box::new(storage)))
}

pub fn open_appendable_memmap_vector_storage_byte(
    path: &Path,
    dim: usize,
    distance: Distance,
) -> OperationResult<VectorStorageEnum> {
    let storage = open_appendable_memmap_vector_storage_impl(path, dim, distance)?;

    Ok(VectorStorageEnum::DenseAppendableMemmapByte(Box::new(
        storage,
    )))
}

pub fn open_appendable_memmap_vector_storage_half(
    path: &Path,
    dim: usize,
    distance: Distance,
) -> OperationResult<VectorStorageEnum> {
    let storage = open_appendable_memmap_vector_storage_impl(path, dim, distance)?;

    Ok(VectorStorageEnum::DenseAppendableMemmapHalf(Box::new(
        storage,
    )))
}

pub fn open_appendable_memmap_vector_storage_impl<T: PrimitiveVectorElement>(
    path: &Path,
    dim: usize,
    distance: Distance,
) -> OperationResult<AppendableMmapDenseVectorStorage<T, ChunkedMmapVectors<T>>> {
    create_dir_all(path)?;

    let vectors_path = path.join(VECTORS_DIR_PATH);
    let deleted_path = path.join(DELETED_DIR_PATH);

    let vectors = ChunkedMmapVectors::<T>::open(
        &vectors_path,
        dim,
        Some(false),
        AdviceSetting::Global,
        Some(false),
    )?;

    let deleted: DynamicMmapFlags = DynamicMmapFlags::open(&deleted_path)?;
    let deleted_count = deleted.count_flags();

    Ok(AppendableMmapDenseVectorStorage {
        vectors,
        deleted,
        distance,
        deleted_count,
        _phantom: Default::default(),
    })
}

pub fn open_appendable_in_ram_vector_storage(
    path: &Path,
    dim: usize,
    distance: Distance,
) -> OperationResult<VectorStorageEnum> {
    let storage =
        open_appendable_in_ram_vector_storage_impl::<VectorElementType>(path, dim, distance)?;

    Ok(VectorStorageEnum::DenseAppendableInRam(Box::new(storage)))
}

pub fn open_appendable_in_ram_vector_storage_byte(
    path: &Path,
    dim: usize,
    distance: Distance,
) -> OperationResult<VectorStorageEnum> {
    let storage = open_appendable_in_ram_vector_storage_impl(path, dim, distance)?;

    Ok(VectorStorageEnum::DenseAppendableInRamByte(Box::new(
        storage,
    )))
}

pub fn open_appendable_in_ram_vector_storage_half(
    path: &Path,
    dim: usize,
    distance: Distance,
) -> OperationResult<VectorStorageEnum> {
    let storage = open_appendable_in_ram_vector_storage_impl(path, dim, distance)?;

    Ok(VectorStorageEnum::DenseAppendableInRamHalf(Box::new(
        storage,
    )))
}

pub fn open_appendable_in_ram_vector_storage_impl<T: PrimitiveVectorElement>(
    path: &Path,
    dim: usize,
    distance: Distance,
) -> OperationResult<AppendableMmapDenseVectorStorage<T, InRamPersistedVectors<T>>> {
    create_dir_all(path)?;

    let vectors_path = path.join(VECTORS_DIR_PATH);
    let deleted_path = path.join(DELETED_DIR_PATH);

    let vectors = InRamPersistedVectors::<T>::open(&vectors_path, dim)?;

    let deleted: DynamicMmapFlags = DynamicMmapFlags::open(&deleted_path)?;
    let deleted_count = deleted.count_flags();

    Ok(AppendableMmapDenseVectorStorage {
        vectors,
        deleted,
        distance,
        deleted_count,
        _phantom: Default::default(),
    })
}

impl<T: PrimitiveVectorElement + Debug, S: ChunkedVectorStorage<T> + Any> AppendableMmapDenseVectorStorage<T, S> {
	pub fn get_chunked_vectors(&self) -> Option<&ChunkedMmapVectors<T>> {
		let any = &self.vectors as &dyn Any;
		// println!("[debug] get_chunked_vectors() called");
		// println!("[debug] actual type of vectors: {}", std::any::type_name_of_val(any));

		// 1. 직접 ChunkedMmapVectors인 경우
		if let Some(chunked) = any.downcast_ref::<ChunkedMmapVectors<T>>() {
			// println!("[debug] matched: ChunkedMmapVectors<T>");
			return Some(chunked);
		}

		// 2. InRamPersistedVectors<T> 내부가 ChunkedMmapVectors일 수도 있음
		if let Some(in_ram) = any.downcast_ref::<InRamPersistedVectors<T>>() {
			// println!("[debug] matched: InRamPersistedVectors<T>");
			return Some(in_ram.get_chunked());
		}

		println!("[debug] ❌ no match in get_chunked_vectors()");
		None
	}
}