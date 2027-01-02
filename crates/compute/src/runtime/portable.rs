use super::{Grid, Handle, Hardware, Memory, Properties};
use anyhow::Result;
use wgpu::util::DeviceExt;

pub(crate) struct Download {
    device: wgpu::Device,
    buffer: wgpu::Buffer,
    size: usize,
    ready: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    submission: wgpu::SubmissionIndex,
}
impl Download {
    pub(super) fn wait(self) -> Result<Vec<u8>> {
        self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(self.submission),
            timeout: None,
        })?;
        self.ready.recv()??;
        let data = self.buffer.slice(..).get_mapped_range()?[..self.size].to_vec();
        Ok(data)
    }
}

pub struct WgpuSetup {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub backend: wgpu::Backend,
}
impl WgpuSetup {
    pub(super) fn properties(&self) -> Properties {
        let limits = self.device.limits();
        let info = self.adapter.get_info();
        Properties {
            hardware: Hardware {
                max_bindings: limits
                    .max_storage_buffers_per_shader_stage
                    .saturating_sub(1),
                max_shared_memory_size: limits.max_compute_workgroup_storage_size as usize,
                plane_size_min: info.subgroup_min_size,
                plane_size_max: info.subgroup_max_size,
                num_streaming_multiprocessors: None,
            },
            memory: Memory {
                max_page_size: limits.max_storage_buffer_binding_size,
            },
            portable: true,
            subgroups: self.device.features().contains(wgpu::Features::SUBGROUP),
        }
    }
    pub(super) fn empty(&self, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        })
    }
    pub(super) fn sync(&self) -> Result<()> {
        self.queue.submit([]);
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        Ok(())
    }
    pub(super) fn write(&self, h: &Handle, data: &[u8]) {
        let view = h.wgpu().unwrap();
        self.queue.write_buffer(view.buffer, view.range.start, data);
    }
    pub(super) fn request(&self, h: &Handle) -> Result<Download> {
        let view = h.wgpu()?;
        let size = view.size();
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: size.max(4),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(view.buffer, view.range.start, &buffer, 0, size);
        let submission = self.queue.submit([encoder.finish()]);
        let (tx, ready) = std::sync::mpsc::sync_channel(1);
        buffer.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = tx.send(result);
        });
        Ok(Download {
            device: self.device.clone(),
            buffer,
            size: size as usize,
            ready,
            submission,
        })
    }
    pub(super) fn compile(&self, module: naga::Module, count: usize) -> wgpu::ComputePipeline {
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Naga(std::borrow::Cow::Owned(module)),
            });
        let entries = (0..=count)
            .map(|i| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: i == count,
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect::<Vec<_>>();
        let bindings = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &entries,
            });
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&bindings)],
                immediate_size: 0,
            });
        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&layout),
                module: &module,
                entry_point: Some("run"),
                compilation_options: Default::default(),
                cache: None,
            })
    }
    pub(super) fn run(
        &self,
        p: &wgpu::ComputePipeline,
        grid: &Grid,
        buffers: &[Handle],
        params: &[u32],
    ) {
        let args = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(params),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let entries = buffers
            .iter()
            .map(|h| h.wgpu().unwrap().buffer)
            .chain([&args])
            .enumerate()
            .map(|(i, buffer)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect::<Vec<_>>();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &p.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(p);
            pass.set_bind_group(0, &group, &[]);
            match grid {
                Grid::Static(x, y, z) => pass.dispatch_workgroups(*x, *y, *z),
                Grid::Dynamic(h) => {
                    pass.dispatch_workgroups_indirect(h.wgpu().unwrap().buffer, h.range().start)
                }
            }
        }
        self.queue.submit([encoder.finish()]);
    }
}
