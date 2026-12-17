# mypackage/myscript_wrapper.py
import subprocess
import os
import sys

class eval_vol:
    @classmethod
    def add_args(cls, parser):
        parser.add_argument('resdir', type=os.path.abspath, help='result directory')
        parser.add_argument('N', type=int, help='epoch number')
        parser.add_argument('method', choices=('kmeans','pc', 'dpc'), default='kmeans', help='choosing an analysis method (default: %(default)s), \
                            dpc is used to reconstruct multi-body dynamics')
        parser.add_argument('num', type=int, help='the number of KMeans clusters or PCs for reconstruction')
        parser.add_argument('apix', type=float, help='desired apix of the output volume')
        parser.add_argument('--num-bodies', default=0, type=int, required=False, help='the number of bodies defined in training (default: %(default)s)')
        parser.add_argument('--masks', type=os.path.abspath, required=False, help='path to the pkl for masks params')
        parser.add_argument('--kmeans', type=int, required=False, help='the kmeans folder to select the template to be deformed')
        parser.add_argument('--dfk', type=int, required=False, help='the kmeans center serving as the template to be deformed')
        parser.add_argument('--flip', action='store_true', required=False, help='invert handness of the reconstruction')

    @classmethod
    def main(cls, args):
        script_path = os.path.join(os.path.dirname(__file__), 'eval_vol.sh')
        if args.flip:
            flip='--flip'
        else:
            flip=''
        if args.method == 'dpc':
            assert args.kmeans is not None and args.dfk is not None
            subprocess.run(['bash', script_path, args.resdir, str(args.N), args.method, str(args.num), str(args.apix), args.masks, str(args.kmeans), str(args.dfk), flip], check=True)
        else:
            subprocess.run(['bash', script_path, args.resdir, str(args.N), args.method, str(args.num), str(args.apix), str(args.num_bodies), flip], check=True)

class analyze:
    @classmethod
    def add_args(cls, parser):
        parser.add_argument('resdir', type=os.path.abspath, help='result directory')
        parser.add_argument('N', type=int, help='epoch number to be analyzed')
        parser.add_argument('numpc', type=int, help='number of PCs')
        parser.add_argument('numk', type=int, help='number of KMeans clusters')
        parser.add_argument('--psample', type=int, default=10, required=False,
                            help='number of samples generated per PC traversal (default: %(default)s)')
        parser.add_argument('--skip-umap', action='store_true', required=False, help='instead of learn a umap embedding, loading one from umap.pkl (default: %(default)s)')
        parser.add_argument('--umap-cores', type=int, default=-1, required=False,
                            help='Number of CPU cores for UMAP n_jobs; use -1 for all cores (default: %(default)s)')

    @classmethod
    def main(cls, args):
        script_path = os.path.join(os.path.dirname(__file__), 'analyze.sh')
        cmd = ['bash', script_path, args.resdir, str(args.N), str(args.numpc), str(args.numk), str(args.psample)]
        if args.skip_umap:
            cmd.append('--skip-umap')
        cmd.extend(['--umap-cores', str(args.umap_cores)])
        subprocess.run(cmd, check=True)

class parse_pose:
    @classmethod
    def add_args(cls, parser):
        parser.add_argument('starfile', type=os.path.abspath, help='starfile for images')
        parser.add_argument('D', type=int, help='the size of image in the input stack')
        parser.add_argument('apix', type=float, help='the apix of the input stack')
        parser.add_argument('resdir', type=os.path.abspath, help='result folder storing training results')
        parser.add_argument('N', type=int, help='epoch number')
        parser.add_argument('kmeans', type=int, help='KMeans clusters for classification')
        parser.add_argument('--relion31', action='store_true', help='if the input starfile is of version 3.1')

    @classmethod
    def main(cls, args):
        script_path = os.path.join(os.path.dirname(__file__), 'parse_pose.sh')
        if args.relion31:
            subprocess.run(['bash', script_path, args.starfile, str(args.D), str(args.apix), args.resdir, str(args.N), str(args.kmeans), '--relion31'], check=True)
        else:
            subprocess.run(['bash', script_path, args.starfile, str(args.D), str(args.apix), args.resdir, str(args.N), str(args.kmeans),], check=True)

class create_mask:
    @classmethod
    def add_args(cls, parser):
        parser.add_argument('input', type=os.path.abspath, help='input volume (.mrc/.map)')
        parser.add_argument('-o', '--output', type=os.path.abspath, required=True, help='output mask MRC')
        parser.add_argument('--threshold', type=float, required=False, help='absolute threshold for mask')
        parser.add_argument('--percentile', type=float, default=99.0, required=False,
                            help='percentile threshold if --threshold not set (default: %(default)s)')
        parser.add_argument('--use-abs', action='store_true', required=False,
                            help='threshold on absolute density')
        parser.add_argument('--largest-component', action='store_true', required=False,
                            help='keep only largest connected component')
        parser.add_argument('--fill-holes', action='store_true', required=False, help='fill holes')
        parser.add_argument('--open', type=int, default=0, required=False, help='opening iterations')
        parser.add_argument('--close', type=int, default=0, required=False, help='closing iterations')
        parser.add_argument('--dilate', type=int, default=0, required=False, help='dilation iterations')
        parser.add_argument('--erode', type=int, default=0, required=False, help='erosion iterations')
        parser.add_argument('--soft-edge', type=float, default=0.0, required=False,
                            help='soft edge width in voxels')
        parser.add_argument('--sphere-radius', type=float, default=None, required=False,
                            help='create spherical mask with this radius (voxels)')
        parser.add_argument('--sphere-center', type=float, nargs=3, required=False,
                            metavar=('CZ', 'CY', 'CX'),
                            help='sphere center in voxel coordinates (z y x)')

    @classmethod
    def main(cls, args):
        script_path = os.path.join(os.path.dirname(__file__), 'create_mask.py')
        cmd = [sys.executable, script_path, args.input, '-o', args.output,
               '--percentile', str(args.percentile),
               '--open', str(args.open), '--close', str(args.close),
               '--dilate', str(args.dilate), '--erode', str(args.erode),
               '--soft-edge', str(args.soft_edge)]
        if args.threshold is not None:
            cmd.extend(['--threshold', str(args.threshold)])
        if args.use_abs:
            cmd.append('--use-abs')
        if args.largest_component:
            cmd.append('--largest-component')
        if args.fill_holes:
            cmd.append('--fill-holes')
        if args.sphere_radius is not None:
            cmd.extend(['--sphere-radius', str(args.sphere_radius)])
        if args.sphere_center is not None:
            cmd.extend(['--sphere-center',
                        str(args.sphere_center[0]),
                        str(args.sphere_center[1]),
                        str(args.sphere_center[2])])
        subprocess.run(cmd, check=True)

class prepare:
    @classmethod
    def add_args(cls, parser):
        parser.add_argument('starfile', type=os.path.abspath, help='starfile for images')
        parser.add_argument('D', type=int, help='the size of image in the input stack')
        parser.add_argument('apix', type=float, help='the apix of the input stack')
        parser.add_argument('--relion31', action='store_true', help='whether the input starfile is of version 3.1')

    @classmethod
    def main(cls, args):
        script_path = os.path.join(os.path.dirname(__file__), 'prepare.sh')
        if args.relion31:
            subprocess.run(['bash', script_path, args.starfile, str(args.D), str(args.apix), '--relion31'], check=True)
        else:
            subprocess.run(['bash', script_path, args.starfile, str(args.D), str(args.apix),], check=True)

class prepare_multi:
    @classmethod
    def add_args(cls, parser):
        parser.add_argument('starfile', type=os.path.abspath, help='starfile for images')
        parser.add_argument('D', type=int, help='the size of image in the input stack')
        parser.add_argument('apix', type=float, help='the apix of the input stack')
        parser.add_argument('masks', type=os.path.abspath, help='starfile storing mask definitions for multi-body refinement')
        parser.add_argument('numb', type=int, help='the number of bodies defined for multi-body refinement')
        parser.add_argument('--volumes', type=os.path.abspath, help='the path to the volume series generated from PCA for defining rotation axes')
        parser.add_argument('--relion31', action='store_true', help='whether the input starfile is of version 3.1')
        parser.add_argument('--outmasks', default='mask_params', help='the name of pkl file storing masks related parameters, \
                            you should omit the filetype name .pkl')

    @classmethod
    def main(cls, args):
        script_path = os.path.join(os.path.dirname(__file__), 'prepare_multi.sh')
        if args.relion31:
            if args.volumes:
                subprocess.run(['bash', script_path, args.starfile, str(args.D), str(args.apix), args.masks, str(args.numb), '--volumes ' + args.volumes, '--outmasks ' + args.outmasks, '--relion31',], check=True)
            else:
                subprocess.run(['bash', script_path, args.starfile, str(args.D), str(args.apix), args.masks, str(args.numb), '', '--outmasks ' + args.outmasks, '--relion31'], check=True)
        else:
            if args.volumes:
                subprocess.run(['bash', script_path, args.starfile, str(args.D), str(args.apix), args.masks, str(args.numb), '--volumes ' + args.volumes, '--outmasks ' + args.outmasks,], check=True)
            else:
                subprocess.run(['bash', script_path, args.starfile, str(args.D), str(args.apix), args.masks, str(args.numb), '--outmasks ' + args.outmasks,], check=True)
