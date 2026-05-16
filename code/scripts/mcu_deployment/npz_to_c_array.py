"""Convert litesensor_int8_weights.npz into a C header for STM32CubeIDE.

Usage:
    python npz_to_c_array.py path/to/litesensor_int8_weights.npz > litesensor_weights.h
"""
import sys, numpy as np

def main():
    if len(sys.argv) != 2:
        print("usage: npz_to_c_array.py <weights.npz>"); sys.exit(1)
    z = np.load(sys.argv[1])
    print("/* Auto-generated from LiteSensor-Net INT8 weights — Apache-2.0 */")
    print("/* MIT-compatible: free to integrate in commercial firmware */")
    print("")
    print("#ifndef LITESENSOR_WEIGHTS_H")
    print("#define LITESENSOR_WEIGHTS_H")
    print("")
    print("#include <stdint.h>")
    print("")
    for k in z.files:
        if k.startswith("_scale__"):
            v = float(z[k]); name = k.replace("_scale__", "")
            print(f"static const float scale_{name.replace('.','_')} = {v:.10e}f;")
        else:
            arr = z[k].astype(np.int8).flatten()
            cname = k.replace(".", "_")
            print(f"static const int8_t {cname}[{arr.size}] = {{")
            for i in range(0, arr.size, 16):
                chunk = arr[i:i+16]
                print("    " + ", ".join(f"{int(x):>4d}" for x in chunk) + ",")
            print("};")
            print()
    print("#endif /* LITESENSOR_WEIGHTS_H */")

if __name__ == "__main__":
    main()
