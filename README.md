Picture note: this repository ships no screenshot, banner or logo of its own in its README (the upstream README carries badges and text only), so no picture is added here rather than an invented one.

## Ovia Inc — MFlashKV fork

This repository is a fork of [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV), held in the Ovia Inc collection as a reference. Modifications by Ovia Inc: this header (Ovia section, Story, and evaluation note), added December 2026. Upstream code and content are otherwise unchanged from the fork point, except where a later commit says so. All credit for the project belongs to the upstream authors and contributors at MiniMax-AI; the licence is MIT, as recorded in the upstream repository.

OVIA is a studio and a lab that designs, builds and runs technology for anyone, in any domain: systems that answer, learn, create, immerse, secure and last, all of it managed end to end. This fork sits on the model infrastructure shelf of that work, beside the GPU and inference infrastructure forks, as the reference for accelerator direct access to NVMe storage.

### What this is

MFlashKV lets accelerator kernels read and write 4 KiB blocks on an NVMe SSD, per the upstream README. Each IoLink owns one NVMe I/O queue pair; applications group requests by link and enqueue two stages on a native stream, and the accelerator issues the first wave during submit and drains the batch during finish. The upstream README documents two initiator backends sharing the same descriptor layout: a CUDA backend, where a GPU warp drives a RoCEv2 queue pair through DOCA GPUNetIO, and an Ascend 950 backend driving a dedicated UDMA queue, plus the Linux target module that owns the NVMe controller and exports its queues. The upstream README also carries a clear safety warning: the target module takes exclusive control of the selected NVMe controller, and a write overwrites the selected block, so the write example belongs on a dedicated offline SSD; this header repeats that warning in full.

### Story

Inference work at scale keeps meeting the storage wall: accelerator memory is fast and small, and the layers around a model need a path to far larger storage that does not route every block through the host CPU. MFlashKV is a direct, documented answer to that path, with one descriptor shape across two accelerator families and the transport design written down in the repository. We forked MiniMax-AI/MFlashKV in December 2026 to hold that reference in the collection, as the pattern book for accelerator storage access in the model infrastructure work: how queue pairs and doorbells are owned, how batches are submitted and drained on a native stream, and how the dangerous parts, controller takeover and raw block writes, are documented plainly enough that an operator cannot miss them. The code stays upstream work under MIT; the fork claims nothing beyond curation, study and reference use.

### What we evaluate

- The IoLink queue pair model and shared descriptor layout across the CUDA and Ascend backends.
- Submit and finish batching on a native stream, as an accelerator I/O pattern.
- The target module ownership model and its documented safety boundaries.
- The transport design documents, beside the GPU infrastructure references already in the collection.

### Version française — section Ovia

Ce dépôt est un fork de [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV), conservé dans la collection Ovia Inc comme référence. Modifications par Ovia Inc : cet en-tête, ajouté en décembre 2026. Le code et le contenu en amont sont par ailleurs inchangés par rapport au point de fork. Tout le crédit du projet revient aux auteurs et contributeurs en amont chez MiniMax-AI; la licence est MIT, telle qu'enregistrée dans le dépôt en amont. Le README en amont avertit que le module cible prend le contrôle exclusif du contrôleur NVMe choisi et qu'une écriture écrase le bloc sélectionné; nous répétons cet avertissement. Nous conservons MFlashKV, qui permet aux noyaux d'accélérateur de lire et d'écrire des blocs de 4 Kio sur un SSD NVMe, comme référence d'infrastructure de modèle : accès direct au stockage pour accélérateurs, étudié comme patron pour les travaux d'inférence que nous exploitons.

### Versión en español — sección Ovia

Este repositorio es un fork de [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV), conservado en la colección de Ovia Inc como referencia. Modificaciones de Ovia Inc: este encabezado, añadido en diciembre de 2026. El código y el contenido originales permanecen por lo demás sin cambios desde el punto de fork. Todo el crédito del proyecto corresponde a los autores y colaboradores originales en MiniMax-AI; la licencia es MIT, según consta en el repositorio original. El README original advierte que el módulo objetivo toma el control exclusivo del controlador NVMe elegido y que una escritura sobrescribe el bloque seleccionado; repetimos esa advertencia. Conservamos MFlashKV, que permite a los núcleos de acelerador leer y escribir bloques de 4 KiB en un SSD NVMe, como referencia de infraestructura de modelos: acceso directo de aceleradores al almacenamiento, estudiado como patrón para el trabajo de inferencia que operamos.

---

# MFlashKV

[![License: MIT](https://img.shields.io/badge/License-MIT-007EC6.svg)](LICENSE)
[![Paper: PDF](https://img.shields.io/badge/Paper-PDF-B45309.svg)](docs/MFlashKV-MiniMax.pdf)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C.svg?logo=cplusplus&logoColor=white)](Makefile)
[![CUDA: SM90+](https://img.shields.io/badge/CUDA-SM90%2B-4C7100.svg?logo=nvidia&logoColor=76B900)](#build)
[![Ascend: 950 AIV](https://img.shields.io/badge/Ascend-950_AIV-CF0A2C.svg?logo=huawei&logoColor=white)](#ascend)
[![NVMe: 4 KiB](https://img.shields.io/badge/NVMe-4_KiB-6F42C1.svg)](API_IOLINK.md)

[Read the paper (PDF)](docs/MFlashKV-MiniMax.pdf)

MFlashKV lets accelerator kernels read and write 4 KiB blocks on an NVMe SSD. Each IoLink owns one NVMe I/O queue pair. Applications group requests by link and enqueue two stages on a native stream. The accelerator issues the first wave during submit and drains the batch during finish. The Linux target owns the controller and exports its queues, data slots and doorbells.

| Initiator | Data path | Public headers |
|---|---|---|
| [NVIDIA CUDA](#cuda) | A GPU warp drives a RoCEv2 RC queue pair through DOCA GPUNetIO. | [Batch descriptors](include/mflashkv/batch.hpp), [CUDA API](include/mflashkv/cuda.hpp) |
| [Ascend 950 AIV](#ascend) | An AIV drives a dedicated UDMA queue to segments exported by a local CPU URMA endpoint. | [Batch descriptors](include/mflashkv/batch.hpp), [Ascend API](include/mflashkv/ascend.hpp) |

The application owns payload memory and chooses the link for each request. Both backends accept the same descriptor array, device-side request counts and per-request status layout. Shared descriptors live in `mflashkv`. The `mflashkv::cuda` and `mflashkv::ascend` APIs supply connection setup and kernel launch on their native streams. [API and ownership](API_IOLINK.md) · [Transport design](DESIGN.md)

## SSD access while the target module is active

The `mflashkv_target.ko` kernel module runs on the SSD host. It takes exclusive control of the selected NVMe controller, creates I/O queues for the initiator and exposes its control interface at `/dev/mflashkv_target`. Before takeover, unmount filesystems, disable swap on the controller and stop I/O to all its namespaces. Once the native `nvme` driver is unbound, Linux loses block-device access to those namespaces and their filesystems.

**Taking over the controller preserves the data on the SSD.** Module startup and shutdown reinitialize the controller and its in-memory queues without formatting or erasing the media. After a read-only session, stop the target, unload the module and rebind the native driver. Linux can then rediscover the original partitions and mount any previously intact filesystems.

**A write overwrites the selected block.** The `write` example bypasses the filesystem and counts 4 KiB blocks from the start of namespace 1. A block can hold file contents, a partition table or filesystem metadata. Overwriting metadata can make the entire filesystem unmountable. Rebinding the driver cannot undo a write. Run the write example on a dedicated offline SSD whose contents you can overwrite. [Target configuration](target/README.md)

## Build

Run `make` to list the available targets. Each initiator target builds its library and both block I/O examples using its own SDK.

| Component | Requirements | Command |
|---|---|---|
| CUDA initiator | Linux x86-64, Hopper or newer GPU, RoCEv2 NIC supported by DOCA GPUNetIO verbs, C++17, CUDA Toolkit, DOCA 3.4, libibverbs and libmlx5 development files, and GPUDirect RDMA peer-memory support for GPU buffer registration | `make -j cuda DEPTH=256` |
| Ascend initiator | Linux AArch64, Ascend 950 AIV, UDMA, CANN with Bisheng, matching ACLSHMEM source and library, HCCP headers, libRA and liburma | `make -j ascend` |
| SSD target | Kernel build tree matching the running kernel, OFED for verbs or UBCORE for URMA | `make target TRANSPORT=verbs` or `make target TRANSPORT=urma` |
| CUDA HBM target | Verbs target requirements plus the CUDA Toolkit | `make target-hbm` |

## Examples

Run commands from the repository root. Each example uses controller index 0, queue ID 1, and a zero-based 4 KiB block number in namespace 1. Before loading either target, confirm that `getconf PAGESIZE` reports 4096 on the SSD host, verify `SSD_BDF` and `SSD_SERIAL`, then unbind the offline controller from its native driver and prevent automatic rebinding. Run `target_ctl` with `CAP_SYS_RAWIO` and access to `/dev/mflashkv_target`. Use a fresh, private directory for endpoint files, which contain access keys. [Target configuration](target/README.md)

### CUDA

The [read](examples/cuda/read.cc) and [write](examples/cuda/write.cc) examples each run a CUDA Graph against a remote verbs target.

1. On the initiator, build the examples. `ARCH` defaults to `sm_90`. The default architecture and `DEPTH=256` put `libmflashkv_cuda.a`, `read` and `write` in `build/cuda/sm_90/d256/`. A space-separated list builds native code for each architecture and PTX for the first. `DEPTH` selects the maximum queue depth (256, 512, 1024 or 2048, default 2048). Build callers with the same `MFLASHKV_IO_DEPTH`.

   ```sh
   make -j cuda DEPTH=256
   ```

2. On the SSD host, load the DRAM-backed target with its local HCA and RoCEv2 GID index. Export the endpoint and copy it to `$RUN_DIRECTORY/target.bin` on the initiator. For an HBM-backed target, follow the [HBM setup](target/README.md#verbs-target-with-hbm).

   ```sh
   make target TRANSPORT=verbs
   sudo insmod target/mflashkv_target.ko bdfs="$SSD_BDF" serials="$SSD_SERIAL" \
       hca="$TARGET_HCA" gid_index="$TARGET_GID_INDEX" queue_count=1 queue_depth=256
   target/target_ctl prepare 0 1 "$RUN_DIRECTORY/target.bin"
   ```

3. On the initiator, use its local GPU, HCA and GID index. Choose one command per connection. A read saves the block to `$RUN_DIRECTORY/block.bin`. A write overwrites the selected block with exactly 4096 bytes from `$INPUT_FILE`.

   ```sh
   build/cuda/sm_90/d256/read "$RUN_DIRECTORY" "$GPU" "$HCA" "$GID_INDEX" "$BLOCK"
   ```

   ```sh
   build/cuda/sm_90/d256/write "$RUN_DIRECTORY" "$GPU" "$HCA" "$GID_INDEX" "$BLOCK" "$INPUT_FILE"
   ```

4. The program creates `$RUN_DIRECTORY/peer.bin` and waits. Copy the file to the SSD host's run directory, connect the target there, then press Enter on the initiator. The program exits after the transfer completes.

   ```sh
   target/target_ctl connect 0 1 "$RUN_DIRECTORY/peer.bin"
   ```

### Ascend

The [read](examples/ascend/read.cc) and [write](examples/ascend/write.cc) examples use AIV/UDMA and a DRAM-backed target on the same host. They run two ACLSHMEM ranks on distinct ACL device ordinals. Rank 0 (`DEVICE`) owns the link. Rank 1 (`PEER_DEVICE`) participates in symmetric allocation and runtime setup and teardown.

1. In Bash, load CANN and build `libmflashkv_ascend.so`, `read` and `write` in `build/ascend/`. Use ACLSHMEM headers from the source revision used to build the installed library. The build has been verified with CANN 9.2.0 and HCCP headers from hcomm 9.2.2.

   ```bash
   source /path/to/cann/set_env.sh
   export SHMEM_SRC=/path/to/matching/shmem-source
   export SHMEM_PREFIX=/path/to/matching/shmem-install
   export HCCP_INCLUDE=/path/to/hccp/inc/network
   export LD_LIBRARY_PATH="$SHMEM_PREFIX/lib:$LD_LIBRARY_PATH"
   make -j ascend
   ```

2. Build the UDMA target and load it with the CPU URMA device (`CPU_UDMA`) and its EID (`CPU_EID`). The backend uses depth 256. Set `ENDPOINT` to a new file path in the private run directory. The initiator needs read access to this file.

   ```sh
   make target TRANSPORT=urma
   sudo insmod target/mflashkv_target.ko bdfs="$SSD_BDF" serials="$SSD_SERIAL" \
       hca="$CPU_UDMA" urma_eid="$CPU_EID" queue_count=1 queue_depth=256
   target/target_ctl prepare-urma 0 1 "$ENDPOINT"
   ```

3. Set `PHYSICAL_DEVICE` to the HCCP device ID for rank 0 and `NPU_EID` to its source EID in IPv6 text form. Set `BLOCK` to the decimal block number. Both ranks use the same free bootstrap port and endpoint.

   ```bash
   export SHMEM_UID_SESSION_ID=127.0.0.1:49001
   run_block() {
       local exe="$1" file="$2" peer rc=0
       local args=("tcp://$SHMEM_UID_SESSION_ID" "$ENDPOINT" "$CPU_UDMA"
                   "$PHYSICAL_DEVICE" "$NPU_EID" "$BLOCK" "$file")
       "$exe" 1 "$PEER_DEVICE" "${args[@]}" &
       peer=$!
       "$exe" 0 "$DEVICE" "${args[@]}" || rc=$?
       wait "$peer" || return $?
       return "$rc"
   }
   ```

4. Choose one command per freshly prepared queue. A read creates or replaces `output.bin` after successful completion. A write overwrites the selected block with the 4096 bytes in `input.bin`. Before reusing the queue, stop and reinitialize the target and prepare a fresh endpoint file. Choose a free port in `SHMEM_UID_SESSION_ID` for each new pair of ranks.

   ```bash
   run_block build/ascend/read output.bin
   ```

   ```bash
   run_block build/ascend/write input.bin
   ```

### Restore the SSD

After the initiator exits, run `target/target_ctl stop 0` on the SSD host. Once STOP succeeds, wait for any HBM owner to exit, unload `mflashkv_target`, rebind the native NVMe driver and verify the device identity. If STOP fails, keep the module and its active memory in place, resolve the error and retry.
