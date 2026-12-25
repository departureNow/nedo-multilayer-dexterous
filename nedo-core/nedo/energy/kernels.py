import warp as wp

from ..collision.body import BodyShape, triangle_closest_point
from ..collision.separators import separation_eps
from .contact import contact_potential, friction_work

wp.set_module_options({"enable_backward": False})

# Term indices matching physical.TERM_NAMES.
_INERTIA = wp.constant(0)
_STRETCHING = wp.constant(1)
_BENDING = wp.constant(2)
_GRAVITY = wp.constant(3)
_BODY_CONTACT = wp.constant(4)
_BODY_FRICTION = wp.constant(5)
_CLOTH_CONTACT = wp.constant(6)
_CLOTH_FRICTION = wp.constant(7)


@wp.func
def stretching(a: wp.vec3, b: wp.vec3, dm00: float, dm10: float, dm01: float, dm11: float,
               area: float, mu: float, bulk: float, slope: float,
               compute_values: bool, compute_gradients: bool):
    f0, f1 = a * dm00 + b * dm10, a * dm01 + b * dm11
    cross = wp.cross(f0, f1)
    determinant = wp.dot(cross, cross)
    # Clamp J = sqrt(det) at 1e-10 and extend linearly in det below 1e-20 for C^1 continuity.
    ratio = wp.sqrt(wp.max(determinant, 1e-20))
    value = 0.0
    g1, g2 = wp.vec3(0.0), wp.vec3(0.0)
    if compute_values:
        invariant = wp.dot(f0, f0) + wp.dot(f1, f1)
        density = 0.5 * mu * (invariant - 2.0 * ratio) + 0.5 * bulk * (ratio - 1.0) * (ratio - 1.0)
        if determinant < 1e-20:
            density += slope * (determinant - 1e-20)
        value = area * density
    if compute_gradients:
        derivative = (bulk * (ratio - 1.0) - mu) / (2.0 * ratio)
        if determinant < 1e-20:
            derivative = slope
        p0 = area * (mu * f0 + 2.0 * derivative * wp.cross(f1, cross))
        p1 = area * (mu * f1 + 2.0 * derivative * wp.cross(cross, f0))
        g1, g2 = p0 * dm00 + p1 * dm01, p0 * dm10 + p1 * dm11
    return value, g1, g2


@wp.func
def normal_derivative(normal: wp.vec3, length: float, gradient: wp.vec3):
    return (gradient - normal * wp.dot(normal, gradient)) / length


@wp.func
def bending(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, x3: wp.vec3, weight: float,
            compute_values: bool, compute_gradients: bool):
    a, b, c, d = x2 - x0, x3 - x0, x3 - x1, x2 - x1
    first, second, edge = wp.cross(a, b), wp.cross(c, d), x3 - x2
    al, bl, el = wp.length(first), wp.length(second), wp.length(edge)
    value = 0.0
    zero = wp.vec3(0.0)
    gi, gj, gk, gl = zero, zero, zero, zero
    if al >= 1e-6 and bl >= 1e-6 and el >= 1e-6:
        n1, n2, tangent = first / al, second / bl, edge / el
        cross = wp.cross(n1, n2)
        cosine, sine = wp.dot(n1, n2), wp.dot(tangent, cross)
        angle = wp.atan2(sine, cosine)
        if compute_values:
            value = 0.5 * weight * angle * angle
        if compute_gradients:
            scale = weight * angle / (cosine * cosine + sine * sine)
            dc, ds = -sine * scale, cosine * scale
            g1 = normal_derivative(n1, al, dc * n2 + ds * wp.cross(n2, tangent))
            g2 = normal_derivative(n2, bl, dc * n1 + ds * wp.cross(tangent, n1))
            ge = normal_derivative(tangent, el, ds * cross)
            ga, gb, gc, gd = wp.cross(b, g1), wp.cross(g1, a), wp.cross(d, g2), wp.cross(g2, c)
            gi, gj, gk, gl = -ga - gb, -gc - gd, ga + gd - ge, gb + gc + ge
    return value, gi, gj, gk, gl


@wp.func
def _body_contact_terms(
    i: int, x_i: wp.vec3, current_i: wp.vec3,
    points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, body_stiffness: float, friction: float, epsilon: float,
):
    energy = float(0.0)
    work = float(0.0)
    contact_gradient = wp.vec3(0.0)
    slip_gradient = wp.vec3(0.0)
    for shape in range(points.shape[1]):
        normal = normals[i, shape]
        gap = wp.dot(x_i - points[i, shape], normal)
        value, load = contact_potential(gap, body_radius, body_stiffness)
        if load > 0.0:
            energy += value
            contact_gradient -= load * normal
            relative = x_i - current_i - body_displacement[i, shape]
            f_val, f_grad = friction_work(relative, normal, friction * load, epsilon)
            work += f_val
            slip_gradient += f_grad
    return energy, work, contact_gradient, slip_gradient


@wp.kernel(module="unique", module_options={"enable_backward": False})
def snapshot_body_load(
    x: wp.array[wp.vec3],
    points: wp.array2d[wp.vec3],
    normals: wp.array2d[wp.vec3],
    body_radius: float,
    body_stiffness: float,
    lagged_load: wp.array2d[float],
):
    i = wp.tid()
    for shape in range(points.shape[1]):
        normal = normals[i, shape]
        gap = wp.dot(x[i] - points[i, shape], normal)
        _, load = contact_potential(gap, body_radius, body_stiffness)
        lagged_load[i, shape] = load


@wp.kernel(module="unique", module_options={"enable_backward": False})
def vertex_gradient_contact_features(
    x: wp.array[wp.vec3], inertial: wp.array[wp.vec3], current: wp.array[wp.vec3],
    mass: wp.array[float], dt: float, gravity: float,
    points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, body_stiffness: float, friction: float, epsilon: float,
    body_mu: wp.array[float],
    lagged_load: wp.array2d[float],
    gradient: wp.array[wp.vec3],
    contact_feat: wp.array2d[float],
    h_diag: wp.array[float],
):
    i = wp.tid()
    h_inert = mass[i] / (dt * dt)
    total = h_inert * (x[i] - inertial[i])
    total[1] += gravity * mass[i]

    load_sum = float(0.0)
    pen_max = float(0.0)
    n_acc = wp.vec3(0.0)
    s_acc = wp.vec3(0.0)
    vsep_acc = float(0.0)
    mu_acc = float(0.0)
    k_n_tot = float(0.0)
    k_t_tot = float(0.0)

    has_mu = body_mu.shape[0] > 0
    has_lag = lagged_load.shape[0] > 0
    inv_r = 1.0 / wp.max(body_radius, 1.0e-6)
    inv_eps = 1.0 / wp.max(epsilon, 1.0e-7)

    if points.shape[0] > 0:
        for shape in range(points.shape[1]):
            normal = normals[i, shape]
            gap = wp.dot(x[i] - points[i, shape], normal)
            _, load = contact_potential(gap, body_radius, body_stiffness)
            f_load = load
            if has_lag:
                f_load = lagged_load[i, shape]
            if load > 0.0:
                pen = wp.max(body_radius - gap, 0.0)
                total -= load * normal
                pen_max = wp.max(pen_max, pen)
                k_n_tot += 2.0 * body_stiffness * pen * inv_r
            if load > 0.0 or f_load > 0.0:
                bdisp = body_displacement[i, shape]
                v_sep = wp.dot(bdisp, normal)
                # Physical unilateral separation law (Fn=0 => Ft=0): only deactivate tangential friction
                # when separating in the outer contact shell (gap > 0.35*r), NEVER during deep pinched lifting!
                if (v_sep < -5.0e-5 and gap > 0.35 * body_radius) or load <= 0.0:
                    f_load = float(0.0)
                w = wp.max(load, f_load)
                mu_eff = body_mu[shape] if (has_mu and shape < body_mu.shape[0]) else friction
                relative = x[i] - current[i] - bdisp
                if f_load > 0.0:
                    _, f_grad = friction_work(relative, normal, mu_eff * f_load, epsilon)
                    total += f_grad
                tangent = relative - wp.dot(relative, normal) * normal
                s_len = wp.length(tangent)
                if s_len < epsilon:
                    k_t_tot += mu_eff * f_load * (2.0 - s_len * inv_eps) * inv_eps
                elif s_len > 1.0e-7:
                    k_t_tot += mu_eff * f_load / s_len
                load_sum += w
                n_acc += w * normal
                s_acc += w * tangent
                vsep_acc += w * v_sep
                mu_acc += w * mu_eff

    gradient[i] = total
    # Include cloth stretching diagonal Hessian floor (~180 N/m) so free vertices never overshoot local Newton step
    h_diag[i] = h_inert + 180.0 + k_n_tot + k_t_tot

    if load_sum > 0.0:
        inv_l = 1.0 / load_sum
        n_len = wp.length(n_acc)
        n_eff = n_acc / wp.max(n_len, 1.0e-7)
        s_eff = s_acc * inv_l
        s_mag = wp.length(s_eff)
        vsep_eff = vsep_acc * inv_l
        mu_avg = mu_acc * inv_l
        stiff_ratio = wp.log(1.0 + (k_n_tot + k_t_tot) / wp.max(h_inert, 1.0e-4)) / (6.0 * 2.302585093)
        mu_feat = wp.log(1.0 + mu_avg) / (2.0 * 2.302585093)
        contact_feat[i, 0] = 1.0
        contact_feat[i, 1] = wp.clamp(pen_max * inv_r, 0.0, 2.0)
        contact_feat[i, 2] = n_eff[0]
        contact_feat[i, 3] = n_eff[1]
        contact_feat[i, 4] = n_eff[2]
        contact_feat[i, 5] = wp.clamp(stiff_ratio, 0.0, 2.0)
        contact_feat[i, 6] = wp.tanh(s_eff[0] * inv_eps)
        contact_feat[i, 7] = wp.tanh(s_eff[1] * inv_eps)
        contact_feat[i, 8] = wp.tanh(s_eff[2] * inv_eps)
        contact_feat[i, 9] = wp.tanh(s_mag * inv_eps * 0.2)
        contact_feat[i, 10] = wp.tanh(vsep_eff * inv_r)
        contact_feat[i, 11] = wp.clamp(mu_feat, 0.0, 2.0)
    else:
        for c in range(12):
            contact_feat[i, c] = 0.0


@wp.func
def vertex_energy(
    i: int,
    x: wp.array[wp.vec3], inertial: wp.array[wp.vec3], current: wp.array[wp.vec3],
    mass: wp.array[float], dt: float, gravity: float,
    points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, body_stiffness: float, friction: float, epsilon: float,
    values: wp.array2d[float],
):
    displacement = x[i] - inertial[i]
    values[_INERTIA, i] = mass[i] * wp.dot(displacement, displacement) / (2.0 * dt * dt)
    values[_GRAVITY, i] = gravity * mass[i] * x[i][1]
    if points.shape[0] > 0:
        energy, work, _contact_grad, _slip_grad = _body_contact_terms(
            i, x[i], current[i], points, body_displacement, normals,
            body_radius, body_stiffness, friction, epsilon)
        values[_BODY_CONTACT, i] = energy
        values[_BODY_FRICTION, i] = work


@wp.func
def stretching_energy(
    f: int,
    x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], dm: wp.array3d[float], area: wp.array[float],
    mu: float, bulk: float, slope: float,
    values: wp.array2d[float],
):
    i, j, k = faces[f, 0], faces[f, 1], faces[f, 2]
    value, _g1, _g2 = stretching(x[j] - x[i], x[k] - x[i],
        dm[f, 0, 0], dm[f, 1, 0], dm[f, 0, 1], dm[f, 1, 1], area[f], mu, bulk, slope,
        True, False)
    values[_STRETCHING, f] = value


@wp.func
def bending_energy(
    h: int,
    x: wp.array[wp.vec3], hinges: wp.array2d[wp.int32], weight: wp.array[float],
    values: wp.array2d[float],
):
    i, j, k, l = hinges[h, 0], hinges[h, 1], hinges[h, 2], hinges[h, 3]
    value, _gi, _gj, _gk, _gl = bending(x[i], x[j], x[k], x[l], weight[h], True, False)
    values[_BENDING, h] = value


@wp.func
def _vt_cull_and_closest(point: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, radius: float):
    lower, upper = wp.min(a, wp.min(b, c)), wp.max(a, wp.max(b, c))
    magnitude = wp.max(1.0, wp.max(wp.max(wp.abs(point)), wp.max(wp.max(wp.abs(lower)), wp.max(wp.abs(upper)))))
    cutoff = radius + 40.0 * separation_eps(magnitude)
    gap = wp.max(wp.max(lower - point, point - upper), wp.vec3(0.0))
    if wp.dot(gap, gap) > cutoff * cutoff:
        return False, wp.vec3(0.0), wp.vec3(0.0)
    ab, ac = b - a, c - a
    axis = wp.cross(ab, ac)
    axis_squared = wp.length_sq(axis)
    edge_squared = wp.max(wp.length_sq(ab), wp.max(wp.length_sq(ac), wp.length_sq(c - b)))
    point_axis = wp.dot(point - a, axis)
    b_axis, c_axis = wp.dot(ab, axis), wp.dot(ac, axis)
    lower_axis = wp.min(0.0, wp.min(b_axis, c_axis))
    upper_axis = wp.max(0.0, wp.max(b_axis, c_axis))
    separation_axis = wp.max(0.0, wp.max(lower_axis - point_axis, point_axis - upper_axis))
    if axis_squared > 1.e-6 * edge_squared * edge_squared and separation_axis * separation_axis > cutoff * cutoff * axis_squared:
        return False, wp.vec3(0.0), wp.vec3(0.0)
    closest, bary = triangle_closest_point(a, b, c, point)
    return True, point - closest, bary


@wp.func
def _ee_cull_and_closest(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, radius: float, edge_epsilon: float):
    lower1, upper1 = wp.min(a, b), wp.max(a, b)
    lower2, upper2 = wp.min(c, d), wp.max(c, d)
    magnitude = wp.max(1.0, wp.max(wp.max(wp.abs(lower1)), wp.max(wp.abs(upper1))))
    magnitude = wp.max(magnitude, wp.max(wp.max(wp.abs(lower2)), wp.max(wp.abs(upper2))))
    cutoff = radius + 40.0 * separation_eps(magnitude)
    gap = wp.max(wp.max(lower1 - upper2, lower2 - upper1), wp.vec3(0.0))
    if wp.dot(gap, gap) > cutoff * cutoff:
        return False, wp.vec3(0.0), wp.vec2(0.0)
    ab, cd = b - a, d - c
    axis = wp.cross(ab, cd)
    axis_squared = wp.length_sq(axis)
    b_axis = wp.dot(ab, axis)
    c_axis, d_axis = wp.dot(c - a, axis), wp.dot(d - a, axis)
    separation_axis = wp.max(0.0, wp.max(wp.min(0.0, b_axis) - wp.max(c_axis, d_axis),
                                        wp.min(c_axis, d_axis) - wp.max(0.0, b_axis)))
    if axis_squared > 1.e-8 * wp.length_sq(ab) * wp.length_sq(cd) and separation_axis * separation_axis > cutoff * cutoff * axis_squared:
        return False, wp.vec3(0.0), wp.vec2(0.0)
    parameters = wp.closest_point_edge_edge(a, b, c, d, edge_epsilon)
    s, t = parameters[0], parameters[1]
    separation = (a + s * ab) - (c + t * cd)
    return True, separation, wp.vec2(s, t)


@wp.func
def _cloth_contact_terms(
    separation: wp.vec3, ids: wp.vec4i, weights: wp.vec4,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    radius: float, stiffness: float, friction: float, epsilon: float,
):
    distance = wp.length(separation)
    if not wp.isfinite(distance):
        return False, distance, float(0.0), wp.vec3(0.0), wp.vec3(0.0)
    if distance >= radius:
        return False, float(0.0), float(0.0), wp.vec3(0.0), wp.vec3(0.0)
    value, load = contact_potential(distance, radius, stiffness)
    normal = wp.vec3(0.0)
    if distance > 0.0:
        normal = separation / distance
    else:
        load = 0.0
    relative = wp.vec3(0.0)
    for corner in range(4):
        relative += weights[corner] * (x[ids[corner]] - current[ids[corner]])
    work, slip_gradient = friction_work(relative, normal, friction * load, epsilon)
    return True, value, work, -load * normal, slip_gradient


@wp.func
def _resolve_cloth_pair(
    pair: int, vertex_count: int,
    x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    radius: float, edge_epsilon: float,
):
    if pair < vertex_count:
        face = face_ids[pair]
        ids = wp.vec4i(int(vertices[pair]), int(faces[face, 0]), int(faces[face, 1]), int(faces[face, 2]))
        hit, separation, bary = _vt_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius)
        return hit, separation, ids, wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
    row = pair - vertex_count
    first, second = first_edges[row], second_edges[row]
    ids = wp.vec4i(int(edges[first, 0]), int(edges[first, 1]), int(edges[second, 0]), int(edges[second, 1]))
    hit, separation, st = _ee_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius, edge_epsilon)
    return hit, separation, ids, wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1])


@wp.func
def cloth_energy(
    pair: int, vertex_count: int,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    radius: float, stiffness: float, friction: float, epsilon: float, edge_epsilon: float,
    values: wp.array2d[float],
):
    hit, separation, ids, weights = _resolve_cloth_pair(
        pair, vertex_count, x, faces, edges, vertices, face_ids, first_edges, second_edges, radius, edge_epsilon)
    if not hit:
        return
    active, value, work, _contact_force, _slip_gradient = _cloth_contact_terms(
        separation, ids, weights, x, current, radius, stiffness, friction, epsilon)
    if not active:
        if not wp.isfinite(value):
            wp.atomic_add(values, _CLOTH_CONTACT, pair % values.shape[1], value)
        return
    wp.atomic_add(values, _CLOTH_CONTACT, pair % values.shape[1], value)
    wp.atomic_add(values, _CLOTH_FRICTION, pair % values.shape[1], work)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def vertex_gradient(
    x: wp.array[wp.vec3], inertial: wp.array[wp.vec3], current: wp.array[wp.vec3],
    mass: wp.array[float], dt: float, gravity: float,
    points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, body_stiffness: float, friction: float, epsilon: float,
    gradient: wp.array[wp.vec3],
):
    i = wp.tid()
    total = mass[i] * (x[i] - inertial[i]) / (dt * dt)
    total[1] += gravity * mass[i]
    if points.shape[0] > 0:
        _, _, contact_grad, slip_grad = _body_contact_terms(
            i, x[i], current[i], points, body_displacement, normals,
            body_radius, body_stiffness, friction, epsilon)
        total += contact_grad + slip_grad
    gradient[i] = total


@wp.kernel(module="unique", module_options={"enable_backward": False})
def elasticity_gradient(
    x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], dm: wp.array3d[float], area: wp.array[float],
    hinges: wp.array2d[wp.int32], bending_weight: wp.array[float],
    mu: float, bulk: float, slope: float,
    gradient: wp.array[wp.vec3],
):
    idx = wp.tid()
    if idx < faces.shape[0]:
        i, j, k = faces[idx, 0], faces[idx, 1], faces[idx, 2]
        _, g1, g2 = stretching(x[j] - x[i], x[k] - x[i],
            dm[idx, 0, 0], dm[idx, 1, 0], dm[idx, 0, 1], dm[idx, 1, 1],
            area[idx], mu, bulk, slope, False, True)
        wp.atomic_add(gradient, i, -g1 - g2)
        wp.atomic_add(gradient, j, g1)
        wp.atomic_add(gradient, k, g2)
    if idx < hinges.shape[0]:
        h0, h1, h2, h3 = hinges[idx, 0], hinges[idx, 1], hinges[idx, 2], hinges[idx, 3]
        _, gi, gj, gk, gl = bending(x[h0], x[h1], x[h2], x[h3], bending_weight[idx], False, True)
        wp.atomic_add(gradient, h0, gi)
        wp.atomic_add(gradient, h1, gj)
        wp.atomic_add(gradient, h2, gk)
        wp.atomic_add(gradient, h3, gl)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def build_primitive_spheres(
    x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    face_spheres: wp.array[wp.vec4], edge_spheres: wp.array[wp.vec4],
):
    idx = wp.tid()
    if idx < face_spheres.shape[0]:
        a, b, c = x[faces[idx, 0]], x[faces[idx, 1]], x[faces[idx, 2]]
        lo = wp.min(a, wp.min(b, c))
        hi = wp.max(a, wp.max(b, c))
        center = 0.5 * (lo + hi)
        r = wp.max(wp.length(a - center), wp.max(wp.length(b - center), wp.length(c - center)))
        mag = wp.max(1.0, wp.max(wp.max(wp.abs(lo)), wp.max(wp.abs(hi))))
        face_spheres[idx] = wp.vec4(center[0], center[1], center[2], r + 1.0e-5 * mag)
    if idx < edge_spheres.shape[0]:
        ea, eb = x[edges[idx, 0]], x[edges[idx, 1]]
        ec = 0.5 * (ea + eb)
        er = 0.5 * wp.length(eb - ea)
        emag = wp.max(1.0, wp.max(wp.max(wp.abs(ea)), wp.max(wp.abs(eb))))
        edge_spheres[idx] = wp.vec4(ec[0], ec[1], ec[2], er + 1.0e-5 * emag)


@wp.func
def _scatter_contact_gradient(
    separation: wp.vec3, ids: wp.vec4i, weights: wp.vec4,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    radius: float, stiffness: float, friction: float, epsilon: float,
    gradient: wp.array[wp.vec3],
):
    active, _, _, contact_force, slip_gradient = _cloth_contact_terms(
        separation, ids, weights, x, current, radius, stiffness, friction, epsilon)
    if active:
        force = contact_force + slip_gradient
        for corner in range(4):
            wp.atomic_add(gradient, ids[corner], weights[corner] * force)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def cloth_vt_gradient(
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
    face_spheres: wp.array[wp.vec4],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    radius: float, stiffness: float, friction: float, epsilon: float,
    pair_counts: wp.array[int], stride: int, gradient: wp.array[wp.vec3],
):
    vertex_count = vertices.shape[0]
    if pair_counts.shape[0] > 0:
        vertex_count = int(pair_counts[0])
    pair = wp.tid()
    while pair < vertex_count:
        v_id = int(vertices[pair])
        face = int(face_ids[pair])
        point = x[v_id]
        fs = face_spheres[face]
        dx, dy, dz = point[0] - fs[0], point[1] - fs[1], point[2] - fs[2]
        r_lim = fs[3] + radius
        if dx * dx + dy * dy + dz * dz <= r_lim * r_lim:
            ids = wp.vec4i(v_id, faces[face, 0], faces[face, 1], faces[face, 2])
            hit, separation, bary = _vt_cull_and_closest(point, x[ids[1]], x[ids[2]], x[ids[3]], radius)
            if hit:
                weights = wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
                _scatter_contact_gradient(
                    separation, ids, weights, x, current,
                    radius, stiffness, friction, epsilon, gradient)
        pair += stride


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def cloth_ee_gradient(
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], edges: wp.array2d[wp.int32],
    edge_spheres: wp.array[wp.vec4],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    radius: float, stiffness: float, friction: float, epsilon: float, edge_epsilon: float,
    pair_counts: wp.array[int], stride: int, gradient: wp.array[wp.vec3],
):
    edge_count = first_edges.shape[0]
    if pair_counts.shape[0] > 0:
        edge_count = int(pair_counts[1])
    row = wp.tid()
    while row < edge_count:
        first, second = int(first_edges[row]), int(second_edges[row])
        s0 = edge_spheres[first]
        s1 = edge_spheres[second]
        dx, dy, dz = s0[0] - s1[0], s0[1] - s1[1], s0[2] - s1[2]
        r_lim = s0[3] + s1[3] + radius
        if dx * dx + dy * dy + dz * dz <= r_lim * r_lim:
            ids = wp.vec4i(edges[first, 0], edges[first, 1], edges[second, 0], edges[second, 1])
            hit, separation, st = _ee_cull_and_closest(
                x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius, edge_epsilon)
            if hit:
                weights = wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1])
                _scatter_contact_gradient(
                    separation, ids, weights, x, current,
                    radius, stiffness, friction, epsilon, gradient)
        row += stride


@wp.func
def _cloth_contact_terms_lagged(
    separation: wp.vec3, ids: wp.vec4i, weights: wp.vec4,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    radius: float, stiffness: float, friction: float, epsilon: float,
    lagged_load: float, use_lagged: int,
):
    distance = wp.length(separation)
    if not wp.isfinite(distance):
        return False, distance, float(0.0), wp.vec3(0.0), wp.vec3(0.0)
    if distance >= radius:
        return False, float(0.0), float(0.0), wp.vec3(0.0), wp.vec3(0.0)
    value, load = contact_potential(distance, radius, stiffness)
    normal = wp.vec3(0.0)
    if distance > 0.0:
        normal = separation / distance
    else:
        load = 0.0
    f_load = wp.max(load, lagged_load) if (use_lagged != 0 and load > 0.0) else load
    relative = wp.vec3(0.0)
    for corner in range(4):
        relative += weights[corner] * (x[ids[corner]] - current[ids[corner]])
    work, slip_gradient = friction_work(relative, normal, friction * f_load, epsilon)
    return True, value, work, -load * normal, slip_gradient


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def snapshot_cloth_vt_load(
    x: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
    face_spheres: wp.array[wp.vec4],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    radius: float, stiffness: float,
    pinch_flag: wp.array[float], pinch_k_scale: float,
    pair_counts: wp.array[int], stride: int, out_load: wp.array[float],
):
    vertex_count = vertices.shape[0]
    if pair_counts.shape[0] > 0:
        vertex_count = int(pair_counts[0])
    has_pf = pinch_flag.shape[0] > 0
    pair = wp.tid()
    while pair < vertex_count:
        v_id = int(vertices[pair])
        face = int(face_ids[pair])
        point = x[v_id]
        fs = face_spheres[face]
        dx, dy, dz = point[0] - fs[0], point[1] - fs[1], point[2] - fs[2]
        r_lim = fs[3] + radius
        ld = float(0.0)
        if dx * dx + dy * dy + dz * dz <= r_lim * r_lim:
            f0, f1, f2 = faces[face, 0], faces[face, 1], faces[face, 2]
            hit, separation, _bary = _vt_cull_and_closest(point, x[f0], x[f1], x[f2], radius)
            if hit:
                dist = wp.length(separation)
                if dist > 0.0 and dist < radius:
                    k_eff = stiffness
                    if has_pf:
                        pm = wp.max(wp.max(pinch_flag[v_id], pinch_flag[f0]), wp.max(pinch_flag[f1], pinch_flag[f2]))
                        if pm > 0.5:
                            k_eff = stiffness * pinch_k_scale
                    _ev, ld = contact_potential(dist, radius, k_eff)
        out_load[pair] = ld
        pair += stride


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def snapshot_cloth_ee_load(
    x: wp.array[wp.vec3], edges: wp.array2d[wp.int32],
    edge_spheres: wp.array[wp.vec4],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    radius: float, stiffness: float, edge_epsilon: float,
    pinch_flag: wp.array[float], pinch_k_scale: float,
    pair_counts: wp.array[int], stride: int, out_load: wp.array[float],
):
    edge_count = first_edges.shape[0]
    if pair_counts.shape[0] > 0:
        edge_count = int(pair_counts[1])
    has_pf = pinch_flag.shape[0] > 0
    row = wp.tid()
    while row < edge_count:
        first, second = int(first_edges[row]), int(second_edges[row])
        s0, s1 = edge_spheres[first], edge_spheres[second]
        dx, dy, dz = s0[0] - s1[0], s0[1] - s1[1], s0[2] - s1[2]
        r_lim = s0[3] + s1[3] + radius
        ld = float(0.0)
        if dx * dx + dy * dy + dz * dz <= r_lim * r_lim:
            e0, e1 = edges[first, 0], edges[first, 1]
            e2, e3 = edges[second, 0], edges[second, 1]
            hit, separation, _st = _ee_cull_and_closest(x[e0], x[e1], x[e2], x[e3], radius, edge_epsilon)
            if hit:
                dist = wp.length(separation)
                if dist > 0.0 and dist < radius:
                    k_eff = stiffness
                    if has_pf:
                        pm = wp.max(wp.max(pinch_flag[e0], pinch_flag[e1]), wp.max(pinch_flag[e2], pinch_flag[e3]))
                        if pm > 0.5:
                            k_eff = stiffness * pinch_k_scale
                    _ev, ld = contact_potential(dist, radius, k_eff)
        out_load[row] = ld
        row += stride


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def cloth_vt_gradient_pinch(
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
    face_spheres: wp.array[wp.vec4],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    radius: float, stiffness: float, friction: float, epsilon: float,
    pinch_flag: wp.array[float], pinch_k_scale: float, pinch_mu_scale: float,
    lagged_load: wp.array[float],
    pair_counts: wp.array[int], stride: int, gradient: wp.array[wp.vec3],
):
    vertex_count = vertices.shape[0]
    if pair_counts.shape[0] > 0:
        vertex_count = int(pair_counts[0])
    has_pf = pinch_flag.shape[0] > 0
    has_lag = lagged_load.shape[0] > 0
    pair = wp.tid()
    while pair < vertex_count:
        v_id = int(vertices[pair])
        face = int(face_ids[pair])
        point = x[v_id]
        fs = face_spheres[face]
        dx, dy, dz = point[0] - fs[0], point[1] - fs[1], point[2] - fs[2]
        r_lim = fs[3] + radius
        if dx * dx + dy * dy + dz * dz <= r_lim * r_lim:
            ids = wp.vec4i(v_id, faces[face, 0], faces[face, 1], faces[face, 2])
            hit, separation, bary = _vt_cull_and_closest(point, x[ids[1]], x[ids[2]], x[ids[3]], radius)
            if hit:
                k_eff = stiffness
                mu_eff = friction
                if has_pf:
                    pm = wp.max(wp.max(pinch_flag[ids[0]], pinch_flag[ids[1]]), wp.max(pinch_flag[ids[2]], pinch_flag[ids[3]]))
                    if pm > 0.5:
                        k_eff = stiffness * pinch_k_scale
                        mu_eff = friction * pinch_mu_scale
                weights = wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
                ll = lagged_load[pair] if has_lag else float(0.0)
                active, _ev, _wk, contact_force, slip_gradient = _cloth_contact_terms_lagged(
                    separation, ids, weights, x, current, radius, k_eff, mu_eff, epsilon, ll, 1 if has_lag else 0)
                if active:
                    force = contact_force + slip_gradient
                    for corner in range(4):
                        wp.atomic_add(gradient, ids[corner], weights[corner] * force)
        pair += stride


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def cloth_ee_gradient_pinch(
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], edges: wp.array2d[wp.int32],
    edge_spheres: wp.array[wp.vec4],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    radius: float, stiffness: float, friction: float, epsilon: float, edge_epsilon: float,
    pinch_flag: wp.array[float], pinch_k_scale: float, pinch_mu_scale: float,
    lagged_load: wp.array[float],
    pair_counts: wp.array[int], stride: int, gradient: wp.array[wp.vec3],
):
    edge_count = first_edges.shape[0]
    if pair_counts.shape[0] > 0:
        edge_count = int(pair_counts[1])
    has_pf = pinch_flag.shape[0] > 0
    has_lag = lagged_load.shape[0] > 0
    row = wp.tid()
    while row < edge_count:
        first, second = int(first_edges[row]), int(second_edges[row])
        s0, s1 = edge_spheres[first], edge_spheres[second]
        dx, dy, dz = s0[0] - s1[0], s0[1] - s1[1], s0[2] - s1[2]
        r_lim = s0[3] + s1[3] + radius
        if dx * dx + dy * dy + dz * dz <= r_lim * r_lim:
            ids = wp.vec4i(edges[first, 0], edges[first, 1], edges[second, 0], edges[second, 1])
            hit, separation, st = _ee_cull_and_closest(
                x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius, edge_epsilon)
            if hit:
                k_eff = stiffness
                mu_eff = friction
                if has_pf:
                    pm = wp.max(wp.max(pinch_flag[ids[0]], pinch_flag[ids[1]]), wp.max(pinch_flag[ids[2]], pinch_flag[ids[3]]))
                    if pm > 0.5:
                        k_eff = stiffness * pinch_k_scale
                        mu_eff = friction * pinch_mu_scale
                weights = wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1])
                ll = lagged_load[row] if has_lag else float(0.0)
                active, _ev, _wk, contact_force, slip_gradient = _cloth_contact_terms_lagged(
                    separation, ids, weights, x, current, radius, k_eff, mu_eff, epsilon, ll, 1 if has_lag else 0)
                if active:
                    force = contact_force + slip_gradient
                    for corner in range(4):
                        wp.atomic_add(gradient, ids[corner], weights[corner] * force)
        row += stride


@wp.func
def _point_aabb_dist_sq(p: wp.vec3, lo: wp.array2d[float], hi: wp.array2d[float], g: int) -> float:
    dx = wp.max(wp.max(lo[g, 0] - p[0], 0.0), p[0] - hi[g, 0])
    dy = wp.max(wp.max(lo[g, 1] - p[1], 0.0), p[1] - hi[g, 1])
    dz = wp.max(wp.max(lo[g, 2] - p[2], 0.0), p[2] - hi[g, 2])
    return dx * dx + dy * dy + dz * dz


@wp.kernel(module="unique", module_options={"enable_backward": False})
def mark_hand_pinch_zone(
    x: wp.array[wp.vec3],
    points: wp.array2d[wp.vec3],
    normals: wp.array2d[wp.vec3],
    group_lo: wp.array2d[float],
    group_hi: wp.array2d[float],
    slot_offsets: wp.array[wp.int32],
    body_mu: wp.array[float],
    body_radius: float,
    out_flag: wp.array[float],
):
    """Mark cloth vertices inside an actively closing opposing-jaw pinch cavity:
      C_pinch = {x | dist(x, AABB_thumb) <= R_jaw AND dist(x, AABB_fingers) <= R_jaw AND mu_hand > 0.5}.
    Unlike single-surface body_query culling (truncated at cull_radius ~1.35cm), this captures
    ALL interior layers (Layer 2 & Layer 3 of 4-layer trousers) without flickering, and drops
    to 0.0 immediately upon release (mu_hand -> 0.15) for guaranteed zero sticking.
    """
    i = wp.tid()
    p = x[i]
    hit = float(0.0)
    if group_lo.shape[0] >= 5 and body_mu.shape[0] > 0:
        r_jaw2 = 0.032 * 0.032  # 3.2cm opposing-jaw cavity radius (covers 4 cloth layers cleanly)
        if p[1] > 0.002:
            # Right hand: group 1 (thumb) & group 2 (fingers/palm)
            s_r = int(slot_offsets[1])
            if s_r < body_mu.shape[0] and body_mu[s_r] > 0.5:
                if _point_aabb_dist_sq(p, group_lo, group_hi, 1) <= r_jaw2 and _point_aabb_dist_sq(p, group_lo, group_hi, 2) <= r_jaw2:
                    hit = 1.0
            # Left hand: group 3 (thumb) & group 4 (fingers/palm)
            if hit < 0.5:
                s_l = int(slot_offsets[3])
                if s_l < body_mu.shape[0] and body_mu[s_l] > 0.5:
                    if _point_aabb_dist_sq(p, group_lo, group_hi, 3) <= r_jaw2 and _point_aabb_dist_sq(p, group_lo, group_hi, 4) <= r_jaw2:
                        hit = 1.0
    else:
        r_zone = 7.0 * body_radius
        for c in range(1, points.shape[1]):
            pt = points[i, c]
            n = normals[i, c]
            if pt[1] > 0.005 and wp.length_sq(n) > 0.25:
                if wp.dot(p - pt, n) < r_zone:
                    hit = 1.0
                    break
    out_flag[i] = hit


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def reverse_body_vt_gradient(
    x: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    cloth_faces: wp.array2d[wp.int32],
    body_current: wp.array[wp.vec3],
    body_next: wp.array[wp.vec3],
    body_vert_normals: wp.array[wp.vec3],
    body_shapes: wp.array[BodyShape],
    single_mesh: wp.uint64,
    rev_v_ids: wp.array[wp.int32],
    rev_v_sub: wp.array[wp.int32],
    rev_v_slot: wp.array[wp.int32],
    rev_idx: wp.array[wp.int32],
    cloth_face_ids: wp.array[wp.int32],
    rev_count: wp.array[wp.int32],
    body_radius: float,
    body_stiffness: float,
    friction: float,
    body_mu: wp.array[float],
    epsilon: float,
    stride: int,
    gradient: wp.array[wp.vec3],
):
    """Reverse Body-Vertex vs Cloth-Face (BV-CF) signed contact & friction gradient (CUDA-Graph safe).

    Eliminates sharp-tip poke-through (e.g., cone apex / needle / corner piercing cloth triangle interior
    when all 3 cloth vertices lie outside the rigid body):
      1. Computes closest point q = w0*x0 + w1*x1 + w2*x2 on cloth triangle to rigid vertex p_b.
      2. If q is in the outward hemisphere of p_b (dot(q - p_b, n_b_out) >= 0) and d < r_b:
         applies smooth cubic repulsion along n = (q - p_b) / d.
      3. If q is behind p_b (h_out < 0, d < 3.5*r_b): verifies whether q actually penetrated the
         exact watertight single-hull BVH (sign < 0); ONLY if truly inside, pushes the triangle back
         outward along n_b_out (or hull outward normal) with clamped negative gap — NEVER mis-pushing
         normal side-draped cloth and NEVER inverting repulsion into inward suction!
      4. Distributes normal + Coulomb friction gradients to the 3 triangle vertices via barycentric weights.
    """
    n_pairs = int(rev_count[0])
    max_cap = rev_idx.shape[0]
    if n_pairs > max_cap:
        n_pairs = max_cap
    has_mu = body_mu.shape[0] > 0
    n_shapes = body_shapes.shape[0]
    r_inner_max = 3.5 * body_radius
    r_inner_max2 = r_inner_max * r_inner_max

    pair = wp.tid()
    while pair < n_pairs:
        k = int(rev_idx[pair])
        f = int(cloth_face_ids[pair])
        b_vid = int(rev_v_ids[k])
        p_b = body_next[b_vid]
        n_out = body_vert_normals[b_vid]

        i0, i1, i2 = cloth_faces[f, 0], cloth_faces[f, 1], cloth_faces[f, 2]
        q, bary = triangle_closest_point(x[i0], x[i1], x[i2], p_b)
        sep = q - p_b
        d2 = wp.dot(sep, sep)
        if d2 < r_inner_max2:
            d = wp.sqrt(d2)
            h_out = wp.dot(sep, n_out)
            active = False
            gap = body_radius
            normal = n_out

            if h_out >= 0.0:
                if d < body_radius:
                    active = True
                    gap = d
                    if d > 1.0e-6:
                        normal = sep / d
                    else:
                        normal = n_out
            else:
                # Check exact watertight single-hull parity to distinguish true interior poke-through
                # from benign cloth draped along the exterior side of the cone!
                m = int(rev_v_sub[k])
                mesh_id = body_shapes[m].mesh if n_shapes > 1 else single_mesh
                if mesh_id != wp.uint64(0):
                    hit = wp.mesh_query_point_sign_parity(mesh_id, q, r_inner_max)
                    if hit.result and hit.sign < 0.0:
                        active = True
                        # Push smoothly back out along apex outward pseudo-normal (clamped pen <= 3*r_b)
                        gap = wp.max(h_out, -2.0 * body_radius)
                        normal = n_out

            if active:
                _, load = contact_potential(gap, body_radius, body_stiffness)
                if load > 0.0:
                    contact_force = -load * normal
                    b_disp = p_b - body_current[b_vid]
                    v_sep = wp.dot(b_disp, normal)
                    f_load = load
                    if v_sep < -5.0e-5 and gap > 0.35 * body_radius:
                        f_load = float(0.0)
                    slip_gradient = wp.vec3(0.0)
                    if f_load > 0.0:
                        slot = int(rev_v_slot[k])
                        mu_eff = body_mu[slot] if (has_mu and slot < body_mu.shape[0]) else friction
                        q_prev = bary[0] * current[i0] + bary[1] * current[i1] + bary[2] * current[i2]
                        rel = (q - q_prev) - b_disp
                        _, slip_gradient = friction_work(rel, normal, mu_eff * f_load, epsilon)
                    total_f = contact_force + slip_gradient
                    wp.atomic_add(gradient, i0, bary[0] * total_f)
                    wp.atomic_add(gradient, i1, bary[1] * total_f)
                    wp.atomic_add(gradient, i2, bary[2] * total_f)
        pair += stride


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def reverse_body_ee_gradient(
    x: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    cloth_edges: wp.array2d[wp.int32],
    body_current: wp.array[wp.vec3],
    body_next: wp.array[wp.vec3],
    body_edge_quads: wp.array2d[wp.int32],
    body_edge_normals: wp.array[wp.vec3],
    body_shapes: wp.array[BodyShape],
    single_mesh: wp.uint64,
    rev_e_sub: wp.array[wp.int32],
    rev_e_slot: wp.array[wp.int32],
    rev_e_idx: wp.array[wp.int32],
    cloth_edge_ids: wp.array[wp.int32],
    rev_e_count: wp.array[wp.int32],
    body_radius: float,
    body_stiffness: float,
    friction: float,
    body_mu: wp.array[float],
    epsilon: float,
    edge_epsilon: float,
    stride: int,
    gradient: wp.array[wp.vec3],
):
    """Reverse Body-Edge vs Cloth-Edge (BE-CE) signed contact & friction gradient (CUDA-Graph safe).

    Completes the 3-way Bridson/IPC triangle-mesh collision triad (CV-BF + BV-CF + BE-CE),
    eliminating sharp-blade / razor-wedge / square-table-edge slicing through cloth edges:
      1. Computes closest points p_b(s) on rigid sharp edge and q_c(t) on cloth edge.
      2. Outward half-space (dot(q_c - p_b, n_e_out) >= 0) with d < r_b: cubic repulsion along (q_c - p_b)/d.
      3. Behind ridge (h_out < 0, d < 3.5*r_b): verifies exact watertight single-hull sign_parity at q_c;
         ONLY if truly inside the rigid hull (sign < 0), pushes q_c outward along n_e_out with clamped
         negative gap (zero false push on benign side-draped cloth, zero inward suction!).
      4. Distributes normal + Coulomb friction gradients to cloth edge endpoints via (1 - t, t).
    """
    n_pairs = int(rev_e_count[0])
    max_cap = rev_e_idx.shape[0]
    if n_pairs > max_cap:
        n_pairs = max_cap
    has_mu = body_mu.shape[0] > 0
    n_shapes = body_shapes.shape[0]
    r_inner_max = 3.5 * body_radius
    r_inner_max2 = r_inner_max * r_inner_max

    pair = wp.tid()
    while pair < n_pairs:
        k = int(rev_e_idx[pair])
        ce = int(cloth_edge_ids[pair])
        b0 = body_edge_quads[k, 0]
        b1 = body_edge_quads[k, 1]
        c0 = cloth_edges[ce, 0]
        c1 = cloth_edges[ce, 1]

        pb0 = body_next[b0]
        pb1 = body_next[b1]
        xc0 = x[c0]
        xc1 = x[c1]
        st = wp.closest_point_edge_edge(pb0, pb1, xc0, xc1, edge_epsilon)
        s = st[0]
        t = st[1]
        p_b = pb0 + s * (pb1 - pb0)
        q_c = xc0 + t * (xc1 - xc0)
        sep = q_c - p_b
        d2 = wp.dot(sep, sep)
        if d2 < r_inner_max2:
            n_out = body_edge_normals[k]
            d = wp.sqrt(d2)
            h_out = wp.dot(sep, n_out)
            active = False
            gap = body_radius
            normal = n_out

            if h_out >= 0.0:
                if d < body_radius:
                    active = True
                    gap = d
                    if d > 1.0e-6:
                        normal = sep / d
                    else:
                        normal = n_out
            else:
                m = int(rev_e_sub[k])
                mesh_id = body_shapes[m].mesh if n_shapes > 1 else single_mesh
                if mesh_id != wp.uint64(0):
                    hit = wp.mesh_query_point_sign_parity(mesh_id, q_c, r_inner_max)
                    if hit.result and hit.sign < 0.0:
                        active = True
                        gap = wp.max(h_out, -2.0 * body_radius)
                        normal = n_out

            if active:
                _, load = contact_potential(gap, body_radius, body_stiffness)
                if load > 0.0:
                    contact_force = -load * normal
                    pb_prev = body_current[b0] + s * (body_current[b1] - body_current[b0])
                    b_disp = p_b - pb_prev
                    v_sep = wp.dot(b_disp, normal)
                    f_load = load
                    if v_sep < -5.0e-5 and gap > 0.35 * body_radius:
                        f_load = float(0.0)
                    slip_gradient = wp.vec3(0.0)
                    if f_load > 0.0:
                        slot = int(rev_e_slot[k])
                        mu_eff = body_mu[slot] if (has_mu and slot < body_mu.shape[0]) else friction
                        q_prev = current[c0] + t * (current[c1] - current[c0])
                        rel = (q_c - q_prev) - b_disp
                        _, slip_gradient = friction_work(rel, normal, mu_eff * f_load, epsilon)
                    total_f = contact_force + slip_gradient
                    wp.atomic_add(gradient, c0, (1.0 - t) * total_f)
                    wp.atomic_add(gradient, c1, t * total_f)
        pair += stride


@wp.struct
class EnergyTrajectory:
    count: int
    gravity: float
    body_radius: float
    cloth_radius: float
    edge_epsilon: float
    dt: float
    epsilon: float
    x: wp.array[wp.vec3]
    inertial: wp.array[wp.vec3]
    current: wp.array[wp.vec3]
    mass: wp.array[float]
    faces: wp.array2d[wp.int32]
    dm: wp.array3d[float]
    area: wp.array[float]
    hinges: wp.array2d[wp.int32]
    bending_weight: wp.array[float]
    edges: wp.array2d[wp.int32]
    vertices: wp.array[wp.int32]
    face_ids: wp.array[wp.int32]
    first_edges: wp.array[wp.int32]
    second_edges: wp.array[wp.int32]
    points: wp.array2d[wp.vec3]
    body_displacement: wp.array2d[wp.vec3]
    normals: wp.array2d[wp.vec3]
    mu: float
    bulk: float
    slope: float
    body_friction: float
    cloth_friction: float
    body_k: float
    cloth_k: float
    values: wp.array2d[float]


@wp.kernel(grid_stride=True)
def physical_values(t: EnergyTrajectory):
    index = wp.tid()
    if index < t.x.shape[0]:
        vertex_energy(index, t.x, t.inertial, t.current, t.mass, t.dt, t.gravity,
                      t.points, t.body_displacement, t.normals, t.body_radius, t.body_k,
                      t.body_friction, t.epsilon, t.values)
    if index < t.faces.shape[0]:
        stretching_energy(index, t.x, t.faces, t.dm, t.area, t.mu, t.bulk, t.slope, t.values)
    if index < t.hinges.shape[0]:
        bending_energy(index, t.x, t.hinges, t.bending_weight, t.values)
    if t.cloth_k != 0.0 and index < t.vertices.shape[0] + t.first_edges.shape[0]:
        cloth_energy(index, t.vertices.shape[0], t.x, t.current, t.faces, t.edges, t.vertices,
                     t.face_ids, t.first_edges, t.second_edges, t.cloth_radius, t.cloth_k,
                     t.cloth_friction, t.epsilon, t.edge_epsilon, t.values)
