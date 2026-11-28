// Minimal C# / Godot P/Invoke binding over libplatos_key (zero external NuGet deps).
//
// Safety invariants:
//   - Immutable DIn / DOut are queried from native pk_get_info on load; callers
//     cannot pass mismatched output dimensions.
//   - ReaderWriterLockSlim synchronizes Dispose() with in-flight ProjectF32() calls.
//   - Input array length and output byte/element counts are checked before P/Invoke.
//
// SPDX-License-Identifier: Apache-2.0
using System;
using System.Runtime.InteropServices;
using System.Threading;

namespace Atlas.PlatosKey
{
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Ansi)]
    public struct PkError
    {
        public int Code;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 256)]
        public string Message;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Ansi)]
    internal struct PkInfoNative
    {
        public int Layout;
        public int WeightDtype;
        public uint DIn;
        public uint DOut;
        public uint SvdRank;
        public uint PooledDIn;
        public uint PooledDOut;
        public uint NumExtraBranches;
        public uint PrefixTokens;
        public uint SuffixTokens;
        public uint NumTensors;
        public uint NumMetadata;
        public ulong FileSize;
        public double Scale;
        public int HasDonorMean;
        public int HasTargetMean;
        public int HasPerLayerScale;
        public int HasPooledBranch;
        public int HasSinkEmbedding;
        public int ForbiddenCoordD2027ZeroMasked;
        public int SinkMode;
        public int PooledDonorPooling;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 65)]  public string Sha256;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 64)]  public string Format;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 96)]  public string SchemaVersion;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 64)]  public string TargetId;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 64)]  public string TapSpec;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 64)]  public string Method;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)] public string DonorModel;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)] public string TargetModel;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)] public string CartridgeId;
    }

    public sealed class PlatosKeyHandle : IDisposable
    {
        private const string LibName = "platos_key";

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, CharSet = CharSet.Ansi)]
        private static extern int pk_load_file(string path, IntPtr opts, out IntPtr outKey, out PkError err);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        private static extern void pk_free(IntPtr key);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        private static extern int pk_get_info(IntPtr key, out PkInfoNative outInfo);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        private static extern uint pk_output_seq_len(IntPtr key, uint seqLen, uint flags);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        private static extern int pk_project_f32(IntPtr key, float[] inX, uint seqLen, uint flags,
                                                 [Out] float[] outY, out uint outSeqLen, out PkError err);

        private readonly ReaderWriterLockSlim _lock = new ReaderWriterLockSlim();
        private IntPtr _handle;
        private bool _disposed;

        public uint DIn { get; }
        public uint DOut { get; }
        public string Sha256 { get; }

        public PlatosKeyHandle(string safetensorsPath)
        {
            if (string.IsNullOrEmpty(safetensorsPath))
                throw new ArgumentException("Path must be non-empty.", nameof(safetensorsPath));
            if (pk_load_file(safetensorsPath, IntPtr.Zero, out _handle, out var err) != 0 || _handle == IntPtr.Zero)
                throw new InvalidOperationException(err.Message);
            if (pk_get_info(_handle, out var info) != 0 || info.DIn == 0 || info.DOut == 0)
            {
                pk_free(_handle);
                _handle = IntPtr.Zero;
                throw new InvalidOperationException("Failed to query native Plato's Key dimensions.");
            }
            DIn = info.DIn;
            DOut = info.DOut;
            Sha256 = info.Sha256 ?? string.Empty;
        }

        public float[] ProjectF32(float[] x, uint seqLen, uint flags = 0)
        {
            if (x == null) throw new ArgumentNullException(nameof(x));
            if (seqLen == 0) throw new ArgumentOutOfRangeException(nameof(seqLen), "seqLen must be >= 1.");

            ulong expectedIn = (ulong)seqLen * (ulong)DIn;
            if ((ulong)x.LongLength != expectedIn)
                throw new ArgumentException($"Input length {x.LongLength} != seqLen({seqLen}) * DIn({DIn}).", nameof(x));

            _lock.EnterReadLock();
            try
            {
                if (_disposed || _handle == IntPtr.Zero)
                    throw new ObjectDisposedException(nameof(PlatosKeyHandle));

                uint rows = pk_output_seq_len(_handle, seqLen, flags);
                if (rows == 0)
                    throw new OverflowException("Output sequence length overflow.");

                ulong outElems = (ulong)rows * (ulong)DOut;
                if (outElems == 0 || outElems > (ulong)int.MaxValue || outElems > ((ulong)int.MaxValue / sizeof(float)))
                    throw new OverflowException("Output buffer size exceeds managed array limits.");

                var y = new float[(int)outElems];
                if (pk_project_f32(_handle, x, seqLen, flags, y, out uint actual, out var err) != 0)
                    throw new InvalidOperationException(err.Message);
                if (actual != rows)
                    throw new InvalidOperationException($"Projected row count {actual} != expected {rows}.");
                return y;
            }
            finally
            {
                _lock.ExitReadLock();
            }
        }

        public void Dispose()
        {
            IntPtr toFree = IntPtr.Zero;
            _lock.EnterWriteLock();
            try
            {
                if (!_disposed)
                {
                    _disposed = true;
                    toFree = _handle;
                    _handle = IntPtr.Zero;
                }
            }
            finally
            {
                _lock.ExitWriteLock();
            }
            if (toFree != IntPtr.Zero) pk_free(toFree);
            GC.SuppressFinalize(this);
        }

        ~PlatosKeyHandle()
        {
            IntPtr toFree = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (toFree != IntPtr.Zero) pk_free(toFree);
        }
    }
}
