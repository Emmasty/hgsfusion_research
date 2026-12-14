import os

import torch
import tqdm
import time
import glob
import math
from contextlib import nullcontext
from torch.nn.utils import clip_grad_norm_
from pcdet.utils import common_utils, commu_utils
from .radar_query_finetune import enforce_finetune_state


def _trainable_grad_summary(module):
    """Return the unscaled gradient norm and missing-gradient tensor count."""
    parameters = [param for param in module.parameters() if param.requires_grad]
    grad_norms = [torch.linalg.vector_norm(param.grad.detach().float())
                  for param in parameters if param.grad is not None]
    norm = (float(torch.linalg.vector_norm(torch.stack(grad_norms))) if grad_norms else
            (0.0 if not parameters else float('nan')))
    return norm, len(parameters) - len(grad_norms), len(parameters)


def train_one_epoch(model, optimizer, train_loader, model_func, lr_scheduler, accumulated_iter, optim_cfg,
                    rank, tbar, total_it_each_epoch, dataloader_iter, tb_log=None, leave_pbar=False, 
                    use_logger_to_record=False, logger=None, logger_iter_interval=50, cur_epoch=None, 
                    total_epochs=None, ckpt_save_dir=None, ckpt_save_time_interval=300, show_gpu_stat=False,
                    use_amp=False, fp32_offload=False, accumulation_steps=1, *, scaler):
    if not isinstance(accumulation_steps, int) or isinstance(accumulation_steps, bool) or accumulation_steps < 1:
        raise ValueError('accumulation_steps must be a positive integer')
    if total_it_each_epoch == len(train_loader):
        dataloader_iter = iter(train_loader)

    ckpt_save_cnt = 1
    start_it = accumulated_iter % total_it_each_epoch
    # A mid-epoch checkpoint contains completed microbatches, not pending gradients.
    if total_it_each_epoch == len(train_loader):
        for _ in range(start_it):
            next(dataloader_iter)

    optimizer_parameters = [param for group in optimizer.param_groups for param in group['params']]
    consecutive_amp_skips = 0
    amp_skipped_steps = 0
    unwrapped_model = model.module if hasattr(model, 'module') else model
    updates_per_epoch = math.ceil(total_it_each_epoch / accumulation_steps)
    inferred_updates = ((cur_epoch or 0) * updates_per_epoch + start_it // accumulation_steps)
    if not hasattr(unwrapped_model, 'optimizer_steps'):
        unwrapped_model.optimizer_steps = accumulated_iter if accumulation_steps == 1 else inferred_updates
    unwrapped_model.gradient_accumulation_steps = accumulation_steps
    if not hasattr(unwrapped_model, 'successful_optimizer_steps'):
        # Legacy checkpoints lack the exact counter; iteration is the closest
        # available fallback. New checkpoints preserve actual successful steps.
        unwrapped_model.successful_optimizer_steps = int(
            accumulated_iter if accumulation_steps == 1 else inferred_updates)
    online_diffusion = getattr(getattr(unwrapped_model, 'fusion_vfe', None), 'online_diffusion', None)
    occupancy = getattr(getattr(unwrapped_model, 'fusion_vfe', None), 'radar_occupancy', None)
    
    if rank == 0:
        pbar = tqdm.tqdm(total=total_it_each_epoch, leave=leave_pbar, desc='train', dynamic_ncols=True)
        data_time = common_utils.AverageMeter()
        batch_time = common_utils.AverageMeter()
        forward_time = common_utils.AverageMeter()
        losses_m = common_utils.AverageMeter()

    end = time.time()
    window_start = start_it
    for cur_it in range(start_it, total_it_each_epoch):
        try:
            batch = next(dataloader_iter)
        except StopIteration:
            dataloader_iter = iter(train_loader)
            batch = next(dataloader_iter)
            print('new iters')
        
        data_timer = time.time()
        cur_data_time = data_timer - end

        if cur_it == window_start:
            window_end = min((cur_it // accumulation_steps + 1) * accumulation_steps, total_it_each_epoch)
            window_size = window_end - window_start
            # OneCycle uses attempted optimizer updates, including skipped AMP
            # updates, just as the old non-accumulating schedule used iterations.
            schedule_step = ((cur_epoch or 0) * updates_per_epoch + cur_it // accumulation_steps
                             if accumulation_steps > 1 else accumulated_iter)
            lr_scheduler.step(schedule_step, cur_epoch)
            optimizer.zero_grad()
        update_now = cur_it + 1 == window_end

        try:
            cur_lr = float(optimizer.lr)
        except:
            cur_lr = optimizer.param_groups[0]['lr']

        if tb_log is not None:
            tb_log.add_scalar('meta_data/learning_rate', cur_lr, accumulated_iter)

        model.train()
        enforce_finetune_state(unwrapped_model)
        if (getattr(occupancy, 'rsc_gate_enabled', False) and
                not getattr(unwrapped_model, '_keep_rsc_gate_state', False)):
            # Batch-end epoch progress makes the epoch-5 checkpoint fully
            # transitioned. The saved blend also controls standalone evaluation.
            occupancy.rsc_gate.set_training_progress(
                (cur_epoch or 0) + (cur_it + 1) / total_it_each_epoch)
        if online_diffusion is not None:
            online_diffusion.supervision_step = unwrapped_model.successful_optimizer_steps
        if rank == 0 and cur_it == start_it and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        try:
            activation_context = torch.autograd.graph.save_on_cpu() if fp32_offload else nullcontext()
            synchronization = (model.no_sync() if not update_now and hasattr(model, 'no_sync')
                               else nullcontext())
            # DDP no_sync must enclose both forward and backward.
            with synchronization, activation_context:
                with torch.cuda.amp.autocast(enabled=use_amp):
                    loss, tb_dict, disp_dict = model_func(model, batch)
                invalid = (~torch.isfinite(loss.detach())).any().int()
                # Stop all ranks before backward, including on accumulation microbatches.
                if torch.distributed.is_initialized():
                    torch.distributed.all_reduce(invalid, op=torch.distributed.ReduceOp.MAX)
                if invalid.item():
                    losses = {k: float(v) for k, v in tb_dict.items() if 'loss' in k}
                    peaks = {k: float(v) for k, v in getattr(occupancy, 'activation_peaks', {}).items()}
                    message = (
                        f'Non-finite training loss at epoch {cur_epoch + 1}, '
                        f'iteration {cur_it + 1}, rank {rank}: local_loss={loss.item()}, '
                        f'frames={batch.get("frame_id")}, losses={losses}, occupancy_absmax={peaks}'
                    )
                    if logger is not None:
                        logger.error(message)
                    raise FloatingPointError(message)
                # Tail/resumed partial windows are divided by their actual size.
                scaler.scale(loss / window_size).backward()
            if update_now:
                scaler.unscale_(optimizer)
                if rank == 0 and 'diffusion_aux_loss' in tb_dict and (
                        window_start == start_it or cur_it + 1 == total_it_each_epoch or
                        (accumulated_iter + 1) % max(logger_iter_interval or 50, 1) == 0):
                    denoiser = online_diffusion.denoiser
                    grad_norm, grad_none, grad_total = _trainable_grad_summary(denoiser)
                    tb_dict['grad_denoiser_norm_preclip'] = grad_norm
                    tb_dict['grad_denoiser_none'] = grad_none
                    tb_dict['grad_denoiser_param_tensors'] = grad_total
                    if getattr(online_diffusion, 'train_condition_encoder', False):
                        grad_norm, grad_none, grad_total = _trainable_grad_summary(online_diffusion.base)
                        tb_dict['grad_condition_encoder_norm_preclip'] = grad_norm
                        tb_dict['grad_condition_encoder_none'] = grad_none
                        tb_dict['grad_condition_encoder_param_tensors'] = grad_total
                clip_grad_norm_(optimizer_parameters, optim_cfg.GRAD_NORM_CLIP)
                scale_before = scaler.get_scale() if use_amp else None
                scaler.step(optimizer)
                scaler.update()
                skipped = False
                if use_amp:
                    scale_after = scaler.get_scale()
                    skipped = scale_after < scale_before
                    consecutive_amp_skips = consecutive_amp_skips + 1 if skipped else 0
                    amp_skipped_steps += int(skipped)
                    if consecutive_amp_skips >= 50:
                        raise FloatingPointError(
                            f'AMP skipped 50 consecutive optimizer steps at epoch '
                            f'{cur_epoch + 1}, iteration {cur_it + 1}, rank {rank}')
                unwrapped_model.optimizer_steps += 1
                if not skipped:
                    unwrapped_model.successful_optimizer_steps += 1
                window_start = window_end
            if use_amp:
                tb_dict['amp_scale'] = scaler.get_scale()
                tb_dict['amp_skipped_steps'] = amp_skipped_steps
            tb_dict['optimizer_update'] = int(update_now)
            tb_dict['optimizer_steps'] = unwrapped_model.optimizer_steps
            tb_dict['gradient_accumulation_steps'] = accumulation_steps
            tb_dict['successful_optimizer_steps'] = unwrapped_model.successful_optimizer_steps
        except RuntimeError as exc:
            if logger is not None and torch.cuda.is_available() and 'out of memory' in str(exc).lower():
                free_memory, total_memory = torch.cuda.mem_get_info()
                reserved_memory = torch.cuda.memory_reserved()
                logger.error('CUDA OOM: allocated %.2f GiB, reserved %.2f GiB, peak allocated %.2f GiB, peak reserved %.2f GiB',
                             torch.cuda.memory_allocated() / 1024**3,
                             reserved_memory / 1024**3,
                             torch.cuda.max_memory_allocated() / 1024**3,
                             torch.cuda.max_memory_reserved() / 1024**3)
                logger.error('CUDA OOM context: rank %d, device %d, epoch %d, iteration %d, '
                             'frames %s; free %.2f GiB, total %.2f GiB, '
                             'memory outside this PyTorch allocator %.2f GiB',
                             rank, torch.cuda.current_device(), (cur_epoch or 0) + 1, cur_it + 1,
                             batch.get('frame_id'), free_memory / 1024**3, total_memory / 1024**3,
                             (total_memory - free_memory - reserved_memory) / 1024**3)
                logger.error('CUDA allocator state after exception unwinding:\n%s',
                             torch.cuda.memory_summary(abbreviated=True))
            raise

        if rank == 0 and logger is not None and cur_it == start_it and torch.cuda.is_available():
            logger.info('CUDA peak after first training step: allocated %.2f GiB, reserved %.2f GiB',
                        torch.cuda.max_memory_allocated() / 1024**3,
                        torch.cuda.max_memory_reserved() / 1024**3)

        accumulated_iter += 1
 
        cur_forward_time = time.time() - data_timer
        cur_batch_time = time.time() - end
        end = time.time()

        # average reduce
        avg_data_time = commu_utils.average_reduce_value(cur_data_time)
        avg_forward_time = commu_utils.average_reduce_value(cur_forward_time)
        avg_batch_time = commu_utils.average_reduce_value(cur_batch_time)

        # log to console and tensorboard
        if rank == 0:
            batch_size = batch.get('batch_size', None)
            
            data_time.update(avg_data_time)
            forward_time.update(avg_forward_time)
            batch_time.update(avg_batch_time)
            losses_m.update(loss.item() , batch_size)
            
            disp_dict.update({
                'loss': loss.item(), 'lr': cur_lr, 'd_time': f'{data_time.val:.2f}({data_time.avg:.2f})',
                'f_time': f'{forward_time.val:.2f}({forward_time.avg:.2f})', 'b_time': f'{batch_time.val:.2f}({batch_time.avg:.2f})'
            })
            
            if use_logger_to_record:
                if accumulated_iter % logger_iter_interval == 0 or cur_it == start_it or cur_it + 1 == total_it_each_epoch:
                    trained_time_past_all = tbar.format_dict['elapsed']
                    second_each_iter = pbar.format_dict['elapsed'] / max(cur_it - start_it + 1, 1.0)

                    trained_time_each_epoch = pbar.format_dict['elapsed']
                    remaining_second_each_epoch = second_each_iter * (total_it_each_epoch - cur_it)
                    remaining_second_all = second_each_iter * ((total_epochs - cur_epoch) * total_it_each_epoch - cur_it)
                    
                    logger.info(
                        'Train: {:>4d}/{} ({:>3.0f}%) [{:>4d}/{} ({:>3.0f}%)]  '
                        'Loss: {loss.val:#.4g} ({loss.avg:#.3g})  '
                        'LR: {lr:.3e}  '
                        f'Time cost: {tbar.format_interval(trained_time_each_epoch)}/{tbar.format_interval(remaining_second_each_epoch)} ' 
                        f'[{tbar.format_interval(trained_time_past_all)}/{tbar.format_interval(remaining_second_all)}]  '
                        'Acc_iter {acc_iter:<10d}  '
                        'Data time: {data_time.val:.2f}({data_time.avg:.2f})  '
                        'Forward time: {forward_time.val:.2f}({forward_time.avg:.2f})  '
                        'Batch time: {batch_time.val:.2f}({batch_time.avg:.2f})'.format(
                            cur_epoch+1,total_epochs, 100. * (cur_epoch+1) / total_epochs,
                            cur_it,total_it_each_epoch, 100. * cur_it / total_it_each_epoch,
                            loss=losses_m,
                            lr=cur_lr,
                            acc_iter=accumulated_iter,
                            data_time=data_time,
                            forward_time=forward_time,
                            batch_time=batch_time
                            )
                    )
                    if 'diffusion_aux_loss' in tb_dict:
                        geometry_name = 'XYZ set' if 'diffusion_set_loss_weighted' in tb_dict else 'LiDAR depth'
                        geometry_loss = tb_dict.get('diffusion_set_loss_weighted', tb_dict['diffusion_depth_loss_weighted'])
                        logger.info(
                            'Loss parts: non_diffusion %.4f, diffusion %.4f '
                            '(noise %.4f, %s %.4f)',
                            tb_dict['loss_non_diffusion'], tb_dict['diffusion_aux_loss'],
                            tb_dict['diffusion_noise_loss_weighted'],
                            geometry_name, geometry_loss,
                        )
                        if 'grad_denoiser_norm_preclip' in tb_dict:
                            logger.info('Denoiser grad before clipping %.3e, missing %d/%d tensors',
                                        tb_dict['grad_denoiser_norm_preclip'], tb_dict['grad_denoiser_none'],
                                        tb_dict['grad_denoiser_param_tensors'])
                        if 'grad_condition_encoder_norm_preclip' in tb_dict:
                            logger.info('Condition encoder grad before clipping %.3e, '
                                        'missing %d/%d tensors',
                                        tb_dict['grad_condition_encoder_norm_preclip'],
                                        tb_dict['grad_condition_encoder_none'],
                                        tb_dict['grad_condition_encoder_param_tensors'])
                    if use_amp:
                        logger.info('AMP scale %.1f, skipped steps this epoch %d',
                                    tb_dict['amp_scale'], tb_dict['amp_skipped_steps'])
                    if accumulation_steps > 1:
                        logger.info('Gradient accumulation %d; optimizer attempts %d, successful %d; '
                                    'updated on this microbatch %s', accumulation_steps,
                                    unwrapped_model.optimizer_steps, unwrapped_model.successful_optimizer_steps,
                                    update_now)
                    if 'diffusion_weak_matched' in tb_dict:
                        logger.info('S1 weak supervision: direct %d, extra %d, union %d; '
                                    'effective weak mass %.2f, coefficient %.4f; weak loss %.5f',
                                    tb_dict['diffusion_lidar_matched'], tb_dict['diffusion_weak_matched'],
                                    tb_dict['diffusion_supervised_union'], tb_dict['diffusion_weak_effective_mass'],
                                    tb_dict['diffusion_weak_coefficient'], tb_dict['diffusion_weak_aux_loss'])
                    if 'reader_quality_loss' in tb_dict:
                        quality_metric = ('Brier', tb_dict['reader_quality_brier']) if (
                            'reader_quality_brier' in tb_dict) else (
                            'target MSE', tb_dict['reader_quality_target_mse'])
                        logger.info('Reader quality: loss %.5f (direct BCE %.4f, weighted weak BCE %.4f); '
                                    'direct %d, weak %d, positive %.3f, predicted %.3f, %s %.4f; '
                                    'gate std %.4f, pure-generated %.4f, mixed %.4f',
                                    tb_dict['reader_quality_loss'], tb_dict['reader_quality_direct_bce'],
                                    tb_dict['reader_quality_weak_bce_weighted'],
                                    tb_dict['reader_quality_direct_count'], tb_dict['reader_quality_weak_count'],
                                    tb_dict['reader_quality_positive_fraction'], tb_dict['reader_quality_observed_mean'],
                                    *quality_metric, tb_dict['pillar_generated_gate_std'],
                                    tb_dict['pillar_generated_only_gate_mean'], tb_dict['pillar_mixed_gate_mean'])
                        if 'reader_quality_brier' not in tb_dict:
                            logger.info('Reader continuous target: mean %.4f, MSE %.4f, MAE %.4f',
                                        tb_dict['reader_quality_target_mean'], tb_dict['reader_quality_target_mse'],
                                        tb_dict['reader_quality_target_mae'])
                    if 'image_depth_valid_count' in tb_dict:
                        logger.info('Image depth: loss %.4f; valid LiDAR cells %d (%.3f%%)',
                                    tb_dict['loss_depth'], tb_dict['image_depth_valid_count'],
                                    100 * tb_dict['image_depth_valid_fraction'])
                    if 'diffusion_reference_loss' in tb_dict:
                        logger.info('Reference depth: loss %.5f; direct/S1/surface MAE %.3f/%.3f/%.3fm; '
                                    'positive-weight labels %d/%d/%d',
                                    tb_dict['diffusion_reference_loss'],
                                    tb_dict['diffusion_reference_direct_mae_m'],
                                    tb_dict['diffusion_reference_weak_mae_m'],
                                    tb_dict['diffusion_reference_surface_mae_m'],
                                    tb_dict['diffusion_reference_direct_count'],
                                    tb_dict['diffusion_reference_weak_count'],
                                    tb_dict['diffusion_reference_surface_count'])
                    if 'diffusion_surface_matched' in tb_dict:
                        logger.info('LiDAR surface: eligible %d, accepted %d, positive-weight %d; '
                                    'mass %.2f, coefficient %.4f, loss %.5f; plane RMSE %.3fm, '
                                    'depth uncertainty %.3fm; quality labels %d',
                                    tb_dict['diffusion_surface_eligible'], tb_dict['diffusion_surface_matched'],
                                    tb_dict['diffusion_surface_positive_queries'], tb_dict['diffusion_surface_effective_mass'],
                                    tb_dict['diffusion_surface_coefficient'], tb_dict['diffusion_surface_aux_loss'],
                                    tb_dict['diffusion_surface_rmse_m'], tb_dict['diffusion_surface_depth_uncertainty_m'],
                                    tb_dict.get('reader_quality_surface_count', 0))
                    if 'rqvr_raw_points' in tb_dict:
                        logger.info('Radar-query residual: raw %d, valid %.3f, active %.3f; '
                                    'gate %.4f, gain %.4f, residual/base norm %.4f',
                                    tb_dict['rqvr_raw_points'], tb_dict['rqvr_valid_fraction'],
                                    tb_dict['rqvr_active_fraction'], tb_dict['rqvr_gate_mean'],
                                    tb_dict['rqvr_gain'], tb_dict['rqvr_residual_ratio'])
                    if 'pillar_generated_points' in tb_dict:
                        logger.info(
                            'Pillar inputs: real %d, generated %d; cells real %d, generated %d, '
                            'generated-only %d, mixed %d; generated weight %.4f, gate %.4f, '
                            'reader update/real norm %.4f',
                            tb_dict['pillar_real_points'], tb_dict['pillar_generated_points'],
                            tb_dict['pillar_real_cells'], tb_dict['pillar_generated_cells'],
                            tb_dict['pillar_generated_only_cells'], tb_dict['pillar_mixed_cells'],
                            tb_dict['pillar_generated_weight_mean'], tb_dict['pillar_generated_gate_mean'],
                            tb_dict['pillar_generated_update_ratio'])
                    
                    if show_gpu_stat and accumulated_iter % (3 * logger_iter_interval) == 0:
                        # To show the GPU utilization, please install gpustat through "pip install gpustat"
                        gpu_info = os.popen('gpustat').read()
                        logger.info(gpu_info)
            else:                
                pbar.update()
                pbar.set_postfix(dict(total_it=accumulated_iter))
                tbar.set_postfix(disp_dict)
                # tbar.refresh()

            if tb_log is not None:
                tb_log.add_scalar('train/loss', loss, accumulated_iter)
                tb_log.add_scalar('meta_data/learning_rate', cur_lr, accumulated_iter)
                for key, val in tb_dict.items():
                    tb_log.add_scalar('train/' + key, val, accumulated_iter)
            
            # save intermediate ckpt every {ckpt_save_time_interval} seconds         
            time_past_this_epoch = pbar.format_dict['elapsed']
            if update_now and time_past_this_epoch // ckpt_save_time_interval >= ckpt_save_cnt:
                ckpt_name = ckpt_save_dir / 'latest_model'
                save_checkpoint(
                    checkpoint_state(model, optimizer,
                        cur_epoch + int(cur_it + 1 == total_it_each_epoch), accumulated_iter, scaler=scaler), filename=ckpt_name,
                )
                logger.info(f'Save latest model to {ckpt_name}')
                ckpt_save_cnt += 1
                
    if rank == 0:
        pbar.close()
    return accumulated_iter


def train_model(model, optimizer, train_loader, model_func, lr_scheduler, optim_cfg,
                start_epoch, total_epochs, start_iter, rank, tb_log, ckpt_save_dir, train_sampler=None,
                lr_warmup_scheduler=None, ckpt_save_interval=1, max_ckpt_save_num=50,
                merge_all_iters_to_one_epoch=False, use_amp=False, fp32_offload=False,
                use_logger_to_record=False, logger=None, logger_iter_interval=None, ckpt_save_time_interval=None, show_gpu_stat=False, cfg=None,
                scaler=None, epoch_evaluator=None, eval_start_epoch=15, eval_interval=1,
                accumulation_steps=1):
    if eval_start_epoch < 0 or eval_interval < 1:
        raise ValueError('Evaluation start must be nonnegative and interval must be positive')
    accumulated_iter = start_iter
    unwrapped = model.module if hasattr(model, 'module') else model
    previous_accumulation = getattr(unwrapped, 'checkpoint_accumulation_steps', accumulation_steps)
    if logger is not None and previous_accumulation != accumulation_steps:
        logger.info('Resuming with gradient accumulation %d -> %d; keeping optimizer state; '
                    'LR schedule follows current epoch/microbatch progress', previous_accumulation, accumulation_steps)
    # One scaler per training run, including direct callers of train_model.
    # tools/train.py passes the instance whose state was restored at resume.
    if scaler is None:
        scaler = torch.cuda.amp.GradScaler(
            enabled=use_amp, init_scale=optim_cfg.get('LOSS_SCALE_FP16', 2.0**16))

    # use for disable data augmentation hook
    hook_config = cfg.get('HOOK', None) 
    augment_disable_flag = False

    with tqdm.trange(start_epoch, total_epochs, desc='epochs', dynamic_ncols=True, leave=(rank == 0)) as tbar:
        total_it_each_epoch = len(train_loader)
        if merge_all_iters_to_one_epoch:
            assert hasattr(train_loader.dataset, 'merge_all_iters_to_one_epoch')
            train_loader.dataset.merge_all_iters_to_one_epoch(merge=True, epochs=total_epochs)
            total_it_each_epoch = len(train_loader) // max(total_epochs, 1)

        dataloader_iter = iter(train_loader)
        for cur_epoch in tbar:
            if train_sampler is not None:
                train_sampler.set_epoch(cur_epoch)

            # train one epoch
            if lr_warmup_scheduler is not None and cur_epoch < optim_cfg.WARMUP_EPOCH:
                cur_scheduler = lr_warmup_scheduler
            else:
                cur_scheduler = lr_scheduler
            
            augment_disable_flag = disable_augmentation_hook(hook_config, dataloader_iter, total_epochs, cur_epoch, cfg, augment_disable_flag, logger)
            accumulated_iter = train_one_epoch(
                model, optimizer, train_loader, model_func,
                lr_scheduler=cur_scheduler,
                accumulated_iter=accumulated_iter, optim_cfg=optim_cfg,
                rank=rank, tbar=tbar, tb_log=tb_log,
                leave_pbar=(cur_epoch + 1 == total_epochs),
                total_it_each_epoch=total_it_each_epoch,
                dataloader_iter=dataloader_iter, 
                
                cur_epoch=cur_epoch, total_epochs=total_epochs,
                use_logger_to_record=use_logger_to_record, 
                logger=logger, logger_iter_interval=logger_iter_interval,
                ckpt_save_dir=ckpt_save_dir, ckpt_save_time_interval=ckpt_save_time_interval, 
                show_gpu_stat=show_gpu_stat,
                use_amp=use_amp, fp32_offload=fp32_offload, scaler=scaler,
                accumulation_steps=accumulation_steps
            )

            # save trained model
            trained_epoch = cur_epoch + 1
            evaluate_now = (epoch_evaluator is not None and eval_start_epoch > 0 and
                            trained_epoch >= eval_start_epoch and
                            (trained_epoch - eval_start_epoch) % eval_interval == 0)
            if (trained_epoch % ckpt_save_interval == 0 or evaluate_now) and rank == 0:

                ckpt_list = glob.glob(str(ckpt_save_dir / 'checkpoint_epoch_*.pth'))
                ckpt_list.sort(key=os.path.getmtime)

                if ckpt_list.__len__() >= max_ckpt_save_num:
                    for cur_file_idx in range(0, len(ckpt_list) - max_ckpt_save_num + 1):
                        os.remove(ckpt_list[cur_file_idx])

                ckpt_name = ckpt_save_dir / ('checkpoint_epoch_%d' % trained_epoch)
                save_checkpoint(
                    checkpoint_state(model, optimizer, trained_epoch, accumulated_iter, scaler=scaler), filename=ckpt_name,
                )
            if evaluate_now:
                # The tail accumulation window is flushed before validation.
                optimizer.zero_grad(set_to_none=True)
                epoch_evaluator(model, trained_epoch, accumulated_iter)


def model_state_to_cpu(model_state):
    model_state_cpu = type(model_state)()  # ordered dict
    for key, val in model_state.items():
        model_state_cpu[key] = val.cpu()
    return model_state_cpu


def checkpoint_state(model=None, optimizer=None, epoch=None, it=None, scaler=None):
    optim_state = optimizer.state_dict() if optimizer is not None else None
    if model is not None:
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            model_state = model_state_to_cpu(model.module.state_dict())
        else:
            model_state = model.state_dict()
    else:
        model_state = None

    try:
        import pcdet
        version = 'pcdet+' + pcdet.__version__
    except:
        version = 'none'

    unwrapped_model = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
    return {'epoch': epoch, 'it': it, 'model_state': model_state, 'optimizer_state': optim_state,
            'optimizer_steps': int(getattr(unwrapped_model, 'optimizer_steps', it or 0)),
            'gradient_accumulation_steps': int(getattr(unwrapped_model, 'gradient_accumulation_steps', 1)),
            'successful_optimizer_steps': int(getattr(unwrapped_model, 'successful_optimizer_steps', it or 0)),
            'scaler_state': scaler.state_dict() if scaler is not None else None, 'version': version}


def save_checkpoint(state, filename='checkpoint'):
    if False and 'optimizer_state' in state:
        optimizer_state = state['optimizer_state']
        state.pop('optimizer_state', None)
        optimizer_filename = '{}_optim.pth'.format(filename)
        if torch.__version__ >= '1.4':
            torch.save({'optimizer_state': optimizer_state}, optimizer_filename, _use_new_zipfile_serialization=False)
        else:
            torch.save({'optimizer_state': optimizer_state}, optimizer_filename)

    filename = '{}.pth'.format(filename)
    temporary_filename = filename + '.tmp'
    if torch.__version__ >= '1.4':
        torch.save(state, temporary_filename, _use_new_zipfile_serialization=False)
    else:
        torch.save(state, temporary_filename)
    os.replace(temporary_filename, filename)


def disable_augmentation_hook(hook_config, dataloader, total_epochs, cur_epoch, cfg, flag, logger):
    """
    This hook turns off the data augmentation during training.
    """
    if hook_config is not None:
        DisableAugmentationHook = hook_config.get('DisableAugmentationHook', None)
        if DisableAugmentationHook is not None:
            num_last_epochs = DisableAugmentationHook.NUM_LAST_EPOCHS
            if (total_epochs - num_last_epochs) <= cur_epoch and not flag:
                DISABLE_AUG_LIST = DisableAugmentationHook.DISABLE_AUG_LIST
                dataset_cfg=cfg.DATA_CONFIG
                logger.info(f'Disable augmentations: {DISABLE_AUG_LIST}')
                dataset_cfg.DATA_AUGMENTOR.DISABLE_AUG_LIST = DISABLE_AUG_LIST
                dataloader._dataset.data_augmentor.disable_augmentation(dataset_cfg.DATA_AUGMENTOR)
                flag = True
    return flag
