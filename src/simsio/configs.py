import fcntl
import logging
import os
import re
from collections import defaultdict, deque
from contextlib import contextmanager
from functools import cached_property
from itertools import chain, product
from pathlib import Path
from shutil import rmtree
from string import Template

import dpath
from ruamel import yaml

from simsio.settings import rc

# TODO by sort_configs but leads to circular imports
# from simsio.analysis.collect import uids_sort

# TODO ensure configs are inside the rc config directory?
# https://stackoverflow.com/questions/3812849/how-to-check-whether-a-directory-is-a-sub-directory-of-another-directory

__all__ = [
    "SimsQuery",
    "as_batch",
    "batch_to_path",
    "cfg_claim",
    "cfg_gen",
    "cfg_glob",
    "cfg_lock",
    "cfg_update",
    "path_to_batch",
]

logger = logging.getLogger(__name__)

yamlsf = yaml.YAML(typ="safe")
yamlrt = yaml.YAML(typ="rt")
yamlrt.width = 8192


CFG_EXT = ".yaml"


def get_cfg_dir():
    return Path(rc["configs"]["directory"])


def reserved_uids():
    return {rc["configs"]["header_tag"], rc["configs"]["header_ref"]}


# TODO use file cache for _config_path_history
HISTORY_FILE = ".simsio_history"
_config_path_history = deque(maxlen=100)


def cfg_glob(pattern=None, cron=False):
    """Returns the config files of the batches matching a glob.

    Parameters
    ----------
    pattern : str, optional
        Batch glob (config path relative to the configs directory, without
        extension), or path of the config(s), see `as_batch`; by default every batch
    cron : bool, optional
        Order chronologically, from the most recently used by this process

    Returns
    -------
    Iterable[Path]
        Paths of the matching config files

    """
    pattern = (as_batch(pattern) or "**/*") + CFG_EXT
    paths = get_cfg_dir().glob(pattern)
    if cron:
        paths = set(paths)
        paths = chain(
            (p for p in _config_path_history if p in paths),
            (p for p in paths if p not in _config_path_history),
        )
    return paths


def path_to_batch(path):
    """Batch of the config at `path` (relative to the cwd); ValueError if the path is
    outside the configs directory.
    """
    root = get_cfg_dir()
    # lexical first: the configs directory may contain symlinks leading out of it;
    # resolved as a fallback, for a path reaching it through a symlink
    try:
        rel = Path(os.path.abspath(path)).relative_to(os.path.abspath(root))
    except ValueError:
        rel = Path(path).resolve().relative_to(root.resolve())
    return str(rel.with_suffix(""))


def as_batch(batch):
    """The batch identifier (or glob) meant by `batch`: the path of a config if it ends
    in `.yaml`, see `path_to_batch`, else an identifier already, returned as is.
    """
    return path_to_batch(batch) if str(batch).endswith(CFG_EXT) else batch


def batch_to_path(batch):
    # not with_suffix: batch names may contain dots
    return Path(get_cfg_dir(), as_batch(batch) + CFG_EXT)


def _merge(dst, src):
    if isinstance(dst, dict) and isinstance(src, dict):
        for k in src:
            if k not in dst:
                dst[k] = src[k]
            else:
                _merge(dst[k], src[k])


def _expand(config, templates):
    if isinstance(config, dict):
        refs = config.pop(rc["configs"]["header_ref"], [])
        if isinstance(refs, str):
            refs = [refs]
        for k in config:
            _expand(config[k], templates)
        for r in reversed(refs):
            _merge(config, templates[r])
    elif isinstance(config, list):
        for v in config:
            _expand(v, templates)


def cfg_load(uid, batch=None, expand=True):
    if uid in reserved_uids():
        raise KeyError(f"Key {uid} is reserved")
    for path in cfg_glob(batch):
        cfgs = _cfg_read(path)
        if cfgs and uid in cfgs:
            break
    else:
        raise KeyError(f"Simulation {uid} config not found")
    while path in _config_path_history:
        _config_path_history.remove(path)
    _config_path_history.appendleft(path)
    return path, _cfg_entry(cfgs, uid, expand)


def _cfg_entry(cfgs, uid, expand=True):
    cfg = cfgs[uid] or {}  # if None then empty dict
    if expand:  # expand config via templates
        _expand(cfg, cfgs.get(rc["configs"]["header_tag"], {}))
    return cfg


def cfg_claim(uid, new_uid, batch=None, template=None):
    """`cfg_load` of `uid` and its rename to `new_uid`, under one exclusive lock: of
    concurrent claims of the same entry exactly one succeeds, the others raise KeyError.
    """
    path, _ = cfg_load(uid, batch, expand=False)  # locate it
    with cfg_lock(path) as f:
        cfgs = yamlsf.load(f)
        if not cfgs or uid not in cfgs:
            raise KeyError(f"Simulation {uid} config already claimed")
        cfg = _cfg_entry(cfgs, uid)
        f.seek(0)
        _rename_uid(f, uid, new_uid, template)
    return path, cfg


@contextmanager
def cfg_lock(path, exclusive=True):
    # lockf is advisory, all processes must actively use it
    # lockf is preferable to flock on NFS
    # shared readers "r", exclusive writers "r+"
    with open(path, "r+" if exclusive else "r") as f:
        fcntl.lockf(f, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        logger.debug("%s-locked config %s", "EX" if exclusive else "SH", path)
        try:
            yield f
        finally:
            fcntl.lockf(f, fcntl.LOCK_UN)


def _cfg_read(path):
    """Safe-load a config under a shared lock (blocks concurrent writers)."""
    with cfg_lock(path, exclusive=False) as f:
        return yamlsf.load(f)


@contextmanager
def cfg_update(f):
    cfgs = yamlrt.load(f)
    yield cfgs
    f.seek(0)
    yamlrt.dump(cfgs, f)
    f.truncate()


def cfg_update_uid(path, old_uid, new_uid, template=None):
    with cfg_lock(Path(path)) as f:
        _rename_uid(f, old_uid, new_uid, template)


def _rename_uid(f, old_uid, new_uid, template=None):
    """Renames the key `old_uid` of the locked config `f` (at its start), and its
    `$old_uid` refs if `template`; KeyError, with `f` untouched, if there is no such key.
    """
    if template is None:
        template = rc["configs"].getboolean("template")
    ref_uid = new_uid.rstrip("~R")
    map_uid = {old_uid: ref_uid} if template and ref_uid != old_uid else None
    missing = KeyError(f"Simulation {old_uid} not in config {f.name}")
    # >1e3 times faster on O(1e3) lines
    if rc["configs"].getboolean("unsafe_update"):
        old_key = re.compile(rf"^{re.escape(old_uid)}(?=:[^\w])")
        # tempfile.SpooledTemporaryFile for large configs? no point
        # because must still fit in memory when loaded as yaml
        cfg = f.readlines()
        found = 0
        for i, l in enumerate(cfg):
            # update uid
            l, n = old_key.subn(new_uid, l, 1)
            found += n
            # template refs
            if map_uid:
                l = Template(l).safe_substitute(map_uid)
            cfg[i] = l
        if not found:
            raise missing
        # copy only once update has been successfully completed
        # (no shutil.copyfile as it voids the lock on f)
        f.seek(0)
        f.writelines(cfg)
        f.truncate()
    else:
        with cfg_update(f) as cfg:
            if old_uid not in cfg:
                raise missing  # before cfg_update dumps
            # update uid
            cfg.insert(list(cfg).index(old_uid), new_uid, cfg.pop(old_uid))
            # template refs
            if map_uid:
                for p, leaf in dpath.search(cfg, "**", yielded=True):
                    if isinstance(leaf, str) and old_uid in leaf:
                        dpath.set(cfg, p, Template(leaf).safe_substitute(map_uid))


def cfg_sort(glob, keys):
    raise NotImplementedError
    tag = rc["configs"]["header_tag"]
    for p in cfg_glob(glob):
        with cfg_lock(p) as f, cfg_update(f) as cfg:
            header = cfg.pop(tag, None)
            for u in reversed(uids_sort(cfg, keys)):  # noqa: F821
                cfg.insert(0, u, cfg.pop(u))
            if header:
                cfg.insert(0, tag, header)


def cfg_pop(*uids, batch=None):
    cfgs_paths = defaultdict(set)
    for u in uids:  # TODO: use SimsQuery
        p, _ = cfg_load(u, batch, expand=False)
        cfgs_paths[p].add(u)
    for p, us in cfgs_paths.items():
        with cfg_lock(p) as f, cfg_update(f) as cfg:
            for u in us:
                dirs = set()
                for h in rc["IO-handlers"].values():
                    tpl = Template(h.split(",")[0].strip())
                    # the serializer appends the extension
                    for q in Path().glob(tpl.substitute(uid=u, key="*") + "*"):
                        rmtree(q) if q.is_dir() else q.unlink()
                    d = Path(tpl.substitute(uid=u, key="_")).parent
                    if d.name == u:
                        dirs.add(d)
                for d in dirs:  # per-uid dirs left empty
                    if d.is_dir() and not any(d.iterdir()):
                        d.rmdir()
                cfg.pop(u)
                logger.info(f"Deleted {u}")


def cfg_gen(template, params, glob=None):
    generated = {}
    for path in cfg_glob(glob):
        # hold exclusive lock across load and dump
        with cfg_lock(path) as f, cfg_update(f) as configs:
            header = configs[rc["configs"]["header_tag"]]
            tpl = Template(header[template])
            uids = generated[path_to_batch(path)] = set()
            try:
                keys = params.keys()
                vals = params.values()
            except AttributeError:
                pass
            else:
                params = [dict(zip(keys, vs)) for vs in product(*vals)]
            for prev, ps in enumerate(params):
                yml = tpl.substitute(ps, enum=prev + 1, prev=prev)
                c = yamlrt.load(yml)
                configs |= c
                uids |= set(c)
    return generated


class SimsQuery:
    def __init__(self, *batch_globs, valid_uuid=True, select=None):
        self.batch_globs = tuple(map(as_batch, batch_globs)) or [None]
        self.valid_uuid = valid_uuid
        self.select = select

    @cached_property
    def batches(self):
        if self.valid_uuid:
            # hardcoded default for backward compatibility with old .simsiorc files
            # DEL when default rc file is deployed
            uuid_regex = rc["configs"].get("uuid_regex", "[a-z0-9]{32}")
            select = re.compile(uuid_regex, re.DOTALL).fullmatch
        else:
            select = rc["configs"]["header_tag"].__ne__
        if self.select is not None:
            valid_uuid = select  # keep reference, otherwise recursive select
            select = lambda u: valid_uuid(u) and self.select(u)
        # keeps any config that maches a glob, even if no selected uids
        return {
            path_to_batch(p): [*filter(select, _cfg_read(p) or [])]
            for glob in self.batch_globs
            for p in cfg_glob(glob)
        }

    @cached_property
    def uids(self):
        return {u: b for b, us in self.batches.items() for u in us}

    def __iter__(self):
        return iter(self.uids)

    def __len__(self):
        return len(self.uids)

    def __repr__(self):
        args = f"batch_globs={self.batch_globs}, valid_uuid={self.valid_uuid}"
        return f"{type(self).__name__}({args})"
