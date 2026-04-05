#data_factory

from data_provider.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, Dataset_M4, PSMSegLoader, \
    MSLSegLoader, SMAPSegLoader, SMDSegLoader, SWATSegLoader, UEAloader
from data_provider.uea import collate_fn
from torch.utils.data import DataLoader
import torch

from data_provider.data_loader_pv import Dataset_PV

data_dict = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'custom': Dataset_Custom,
    'm4': Dataset_M4,
    'PSM': PSMSegLoader,
    'MSL': MSLSegLoader,
    'SMAP': SMAPSegLoader,
    'SMD': SMDSegLoader,
    'SWAT': SWATSegLoader,
    'UEA': UEAloader,
    'PV': Dataset_PV  # Register the PV dataset
}

import inspect

def _make_dataset(Data, args, flag):
    # 统一计算通用派生参数
    timeenc = 0 if getattr(args, 'embed', 'timeF') != 'timeF' else 1
    freq    = getattr(args, 'freq', 't')

    # 候选参数池（不同数据集类会各取所需）
    candidates = {
        'args': args,                                 # 有的类叫 args
        'configs': args,                              # 有的类叫 configs
        'root_path': args.root_path,
        'flag': flag,
        'size': [args.seq_len, args.label_len, args.pred_len],
        'features': args.features,
        'data_path': args.data_path,
        'target': args.target,
        'scale': getattr(args, 'scale', True),
        'timeenc': timeenc,
        'freq': freq,
        'seasonal_patterns': getattr(args, 'seasonal_patterns', None),
        'periodicity': getattr(args, 'periodicity', 96),
        'start_time': args.start_time,  # 确保时间范围传递
        'end_time': args.end_time,      # 确保时间范围传递
    }

    # 只保留构造函数真正支持的关键字
    sig = inspect.signature(Data.__init__)
    kwargs = {k: v for k, v in candidates.items() if k in sig.parameters}

    # 部分数据集把第一个位置参数命名为非 args/configs
    # 如果构造函数第一个形参既不是 self 也不是 candidates 里常见名字，你也可以按需补： 
    # （通常不需要，先不做）

    return Data(**kwargs)

def data_provider(args, flag):
    Data = data_dict[args.data]
    timeenc = 0 if args.embed != 'timeF' else 1

    shuffle_flag = False if (flag == 'test' or flag == 'TEST') else True
    drop_last = False
    batch_size = args.batch_size
    freq = args.freq

    if args.task_name == 'anomaly_detection':
        drop_last = False
        data_set = _make_dataset(Data, args, flag)
        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last)
        return data_set, data_loader
    elif args.task_name == 'classification':
        drop_last = False
        data_set = Data(
            args = args,
            root_path=args.root_path,
            flag=flag,
        )

        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last,
            collate_fn=lambda x: collate_fn(x, max_len=args.seq_len)
        )
        return data_set, data_loader
    else:
        if args.data == 'm4':
            drop_last = False
        data_set = _make_dataset(Data, args, flag)
        if args.percent < 1. and flag == 'train':
            num_samples = int(len(data_set) * args.percent)
            indices = torch.randperm(len(data_set))[:num_samples]
            data_set = torch.utils.data.Subset(data_set, indices)
            print(f"Few-shot sampling: {args.percent*100}% of data, {len(data_set)} samples")
        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last)
        return data_set, data_loader
